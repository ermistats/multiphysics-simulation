"""The lightest body inside the rules: what must stay, what may go and what a gram is worth.

References: closed-form volumes, random points tested against the definitions themselves, positions
of the cargo tried one by one, and planar races of a car whose gram was really taken out.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from sim4stem.cli import main
from sim4stem.dynamics.trajectory import GRAVITY
from sim4stem.geometry import car as cars, design, lightest, measure, mesh as meshes, pockets, rules
import known_solids
from sim4stem.geometry.mesh import Mesh, merged, write_stl
from sim4stem.mechanics.study import GRIP, QUICK
from sim4stem.mechanics.vehicle import race
from sim4stem.models import paper

DENSITY = {"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0}      # g/cm3, assumed
CHAMBER_WALL = np.pi * (12.1 ** 2 - 9.1 ** 2) * 50 + np.pi * 9.1 ** 2 * 3 + np.pi ** 2 / 2 * 9 * (9.1 + 4 / np.pi)     # mm3: tube, end, rounded rim (Pappus)
CARGO = 60 * 10 * (55 + 10) / 2


def analysed(mesh, density=DENSITY):
    return cars.analyse(mesh, unit="m", density=density)


def pieces_of(mesh):
    return {name: mesh.part(mesh.labels == k) for k, name in enumerate(mesh.names)}


@pytest.fixture(scope="module")
def model():
    return known_solids.build()


@pytest.fixture(scope="module")
def car(model):
    return analysed(model.mesh)


@pytest.fixture(scope="module")
def worth(car):
    return lightest.worth(car, 0.985, 2.25)


@pytest.fixture(scope="module")
def found(car, worth):
    return lightest.lightest(car, worth=worth)


BOX = (-16.0, 157.0), (-28.0, 28.0), (5.0, 47.0)


@pytest.fixture(scope="module")
def boxed(model):
    """The test car with a plain box as its body and no nose, so that every kept part and the skin have simple shapes."""
    pieces = pieces_of(model.mesh)
    pieces.pop("nose")
    (x0, x1), (_, half), (z0, z1) = BOX
    block, volume = known_solids.loft([(x0, half, z0, z1), (x1, half, z0, z1)])
    block, _ = known_solids.bore(block, volume, 107.0, 9.1, 33.0, 96)
    pieces["body"] = Mesh(block.vertices * 1e-3, block.faces, names=("body",))
    return analysed(merged(pieces.values()))


def of(found, kind):
    """mm3 of one kind of cell."""
    return float((found.kind == kind).sum()) * (1e3 * found.cell) ** 3


# --- volumes against closed forms ---------------------------------------------------------

def test_kept_parts_have_their_textbook_volumes(car, found):
    assert of(found, lightest.WALL_CELL) == pytest.approx(CHAMBER_WALL, rel=0.004)
    assert of(found, lightest.CARGO_CELL) == pytest.approx(CARGO, rel=1e-9)
    # They do not touch in this body, so the bound is their sum.
    assert 1e9 * found.must_stay == pytest.approx(CHAMBER_WALL + CARGO + of(found, lightest.SEAT_CELL), rel=0.003)
    assert 300 < of(found, lightest.SEAT_CELL) < 450
    assert 1e3 * found.least == pytest.approx(0.19 * found.must_stay * 1e6) and 5.8 < 1e3 * found.least < 6.0


def test_seats_are_a_sleeve_round_each_axle(boxed):
    """The rear pin runs through the 56 mm wide box, 16.95 mm below the chamber's axis: a plain sleeve, 3 mm thick, less what the chamber wall shares."""
    thin = lightest.lightest(boxed, wall=2e-3)
    x, z = (thin.origin[k] + (np.arange(thin.kind.shape[k]) + 0.5) * thin.cell for k in (0, 2))
    out = np.hypot(*np.meshgrid(1e3 * x - 130, 1e3 * z - 14.2, indexing="ij"))
    sleeve = (out > 1.5) & (out <= 3.5)
    kept = (thin.kind >= lightest.CARGO_CELL).all(axis=1, where=(np.abs(np.arange(thin.kind.shape[1]) + 0.5 - thin.kind.shape[1] / 2) < 56)[None, :, None])
    assert kept[sleeve].all() and sleeve.sum() * 0.25 == pytest.approx(np.pi * (3.5 ** 2 - 1.5 ** 2), rel=0.03)
    seat = (thin.kind == lightest.SEAT_CELL).sum(axis=1) * 0.5
    assert seat[(out < 1.5)].max() == 0                         # the pin itself is not foam
    front = seat[np.abs(1e3 * x) < 6].sum() * 0.25
    # Two front pins, 17.2 mm inside the box, each with a rounded 2 mm cap at its inner end.
    assert front == pytest.approx(2 * (np.pi * (3.5 ** 2 - 1.5 ** 2) * 17.2 + np.pi * 1.5 ** 2 * 2 + np.pi ** 2 / 2 * 4 * (1.5 + 8 / (3 * np.pi))), rel=0.02)


def test_the_union_by_random_points(boxed):
    """The definitions written out again for two million random points of the box: overlaps are counted once, with and without the skin."""
    wall = 2.0
    thin = lightest.lightest(boxed, wall=1e-3 * wall)
    rng = np.random.default_rng(2)
    x, y, z = (rng.uniform(*side, 1_000_000) for side in BOX)
    size = np.prod([b - a for a, b in BOX])

    def gap(along, out, start, end, radius):
        return np.hypot(np.maximum(out - radius, 0), np.maximum(np.maximum(start - along, along - end), 0))
    void = (x > 107) & (np.hypot(y, z - 33) < 9.1)
    kept = gap(x, np.hypot(y, z - 33), 107, 999, 9.1) <= 3
    for start, end, at in ((10.8, 30, 0), (-30, -10.8, 0), (-28.75, 28.75, 130)):
        near = gap(y, np.hypot(x - at, z - 14.2), start, end, 1.5)
        kept |= (near > 0) & (near <= wall)
    skin = np.min([x + 16, 157 - x, y + 28, 28 - y, z - 5, 47 - z], axis=0) < wall

    def with_cargo(others, front, under, narrow_first):
        share = (x - front) / 60
        share = share if narrow_first else 1 - share
        cargo = (x > front) & (x < front + 60) & (z > under) & (z < under + 10) & (np.abs(y) < 5 + 22.5 * share)
        return ((others | cargo) & ~void).mean() * size
    front, under, narrow = thin.cargo
    assert 1e9 * thin.must_stay == pytest.approx(with_cargo(kept, 1e3 * front, 1e3 * under, narrow), rel=0.006)
    # With the skin the best place differs; no place on a coarse grid of them leaves less.
    tried = [with_cargo(kept | skin, a, b, n) for a in range(0, 71, 14) for b in (5, 7.5, 10, 13.5, 24, 30, 37) for n in (True, False) if not (a > 47 and b > 13.5)]
    assert min(tried) * 0.99 < 1e9 * thin.same_shape < min(tried) * 1.003
    assert thin.same_shape > thin.must_stay


def test_the_skin_of_a_box(boxed):
    """V - (L - 2t)(W - 2t)(H - 2t), and the ring round the chamber's mouth only."""
    thin = lightest.lightest(boxed, wall=2e-3)
    lengths = np.array([b - a for a, b in BOX])
    exact = lengths.prod() - (lengths - 4).prod() - np.pi * 9.1 ** 2 * 2
    assert float(thin.skin.sum()) * 0.125 == pytest.approx(exact, rel=0.005)


# --- the cargo ----------------------------------------------------------------------------

def test_no_other_place_of_the_cargo_leaves_less(boxed):
    best = lightest.lightest(boxed, cell=1e-3)
    solid = best.kind != lightest.AIR
    others = (best.kind == lightest.WALL_CELL) | (best.kind == lightest.SEAT_CELL)
    first, half = int(round(-best.origin[0] / best.cell)), solid.shape[1] // 2
    counts = []
    for turned in (False, True):
        for front in range(0, 71):
            for under in range(solid.shape[2] - 10):
                plate = np.zeros_like(solid)
                for i in range(60):
                    wide = round(5 + 22.5 * ((59 - i if turned else i) + 0.5) / 60)
                    plate[first + front + i, half - wide:half + wide, under:under + 10] = True
                if solid[plate].all():
                    counts.append((others | plate).sum())
    assert len(counts) > 1000 and best.must_stay == pytest.approx(min(counts) * 1e-9, rel=1e-12)
    assert min(counts) < others.sum() + CARGO - 300             # it does pay to share


def test_a_body_that_narrows_to_the_rear_holds_the_cargo_the_other_way_round(model):
    """Half width 28 mm up to x = 40, then down to 13: the 55 mm end can only be in front, because the plate must start behind the front axle."""
    pieces = pieces_of(model.mesh)
    block, volume = known_solids.loft([(-16, 28, 5, 47), (40, 28, 5, 47), (100, 13, 5, 47), (157, 13, 5, 47)])
    block, _ = known_solids.bore(block, volume, 107.0, 9.1, 33.0, 96)
    pieces["body"] = Mesh(block.vertices * 1e-3, block.faces, names=("body",))
    turned = lightest.lightest(analysed(merged(pieces.values())))
    front, _, narrow_in_front = turned.cargo
    assert not narrow_in_front and 0 <= front <= 0.041
    first, before = int(round((front - turned.origin[0]) / turned.cell)), int(round(-turned.origin[0] / turned.cell))
    kept = turned.kind >= lightest.CARGO_CELL
    level = np.flatnonzero((turned.kind == lightest.CARGO_CELL).any(axis=(0, 1)))[10]
    assert kept[first, :, level].sum() == 110 and kept[first + 119, :, level].sum() == 20           # cells of 0.5 mm: 55 and 10 mm
    assert rules.cargo_spare(kept[before:before + 260], turned.cell)[1].max() == pytest.approx(0, abs=turned.cell)


def test_what_is_kept_still_passes_the_rules(car, found):
    cell = found.cell
    before = int(round(-found.origin[0] / cell))
    between = slice(before, before + 260)
    kept = found.kind >= lightest.CARGO_CELL
    assert rules.cargo_spare(kept[between], cell).max() == pytest.approx(0, abs=cell)
    shaved = found.kind == lightest.CARGO_CELL
    shaved[:, :, np.flatnonzero(shaved.any(axis=(0, 1)))[-1]] = False
    assert rules.cargo_spare(shaved[between], cell).max() < 0           # nothing of the plate is to spare
    # The nearest removable cell beside the chamber is 3 mm from its wall.
    x, y, z = np.meshgrid(*(1e3 * (found.origin[k] + (np.arange(n) + 0.5) * cell) for k, n in enumerate(kept.shape)), indexing="ij", sparse=True)
    beside = (found.kind == lightest.SPARE) & (x > 107)
    assert 12.1 <= np.broadcast_to(np.hypot(y, z - 35), kept.shape)[beside].min() < 12.35
    ahead = (found.kind == lightest.SPARE) & (x < 107) & (np.hypot(y, z - 35) < 9)
    assert 104 >= np.broadcast_to(x, kept.shape)[ahead].max() > 103.4


# --- grams and milliseconds ---------------------------------------------------------------

def test_mass_accounts(car, model, found):
    body = 0.19 * model.volume["body"] * 1e6
    whole = 1e3 * car.mass_properties[0]
    assert [1e3 * m for m in (found.body, found.total, found.useful)] == pytest.approx([body, whole, whole - 48.0])
    cells = float((found.kind != lightest.AIR).sum()) * found.cell ** 3
    assert found.must_stay + sum(zone.volume for zone in found.zones) == pytest.approx(cells, rel=1e-12) and cells == pytest.approx(found.volume, rel=0.002)
    assert all(0 <= zone.inside <= zone.volume for zone in found.zones)
    hidden = (found.kind == lightest.SPARE) & ~found.skin
    assert sum(zone.inside for zone in found.zones) == pytest.approx(float(hidden.sum()) * found.cell ** 3)
    text = lightest.describe(car, found, None, 13.9)
    assert "So only 1.52 g are worth taking out, 13.9 ms. The other 24.2 g would come back as ballast." in text


def test_zones_lie_where_their_names_say(found):
    place = {zone.place: 1e3 * zone.centre for zone in found.zones}
    assert len(place) == 8 and "between cargo and chamber" in place
    front, under, _ = found.cargo
    assert place["ahead of the front axle"][0] < 0 < place["front axle to cargo"][0] < 1e3 * front < place["above the cargo"][0] < 1e3 * front + 60
    assert place["below the chamber"][2] < 22.9 < 47.1 < place["above the chamber"][2] and 1e3 * under + 10 < place["above the cargo"][2]
    assert max(abs(centre[1]) for centre in place.values()) < 0.01 and place["beside the chamber"][0] > 104
    values = [zone.worth for zone in found.zones]
    assert values == sorted(values, reverse=True)


def test_a_gram_really_taken_out_is_worth_what_the_ranking_says(car, worth, found):
    """Two planar races of the car without 0.5 g, once from above the chamber and once ahead of the front axle."""
    engine, chassis = cars.engine_car(car, 0.985, 2.25), cars.vehicle_chassis(car)
    mass, centre = engine.mass_g, 1e3 * car.mass_properties[1]

    def time(grams, point):
        left = (mass * centre - grams * 1e3 * point) / (mass - grams)
        moved = chassis.with_(body_com_behind_mm=left[0], body_com_height_mm=left[2])
        return race(engine.with_(mass_g=mass - grams), paper.cartridge(), chassis=moved, grip=GRIP, **QUICK).finish_time
    best, worst = found.zones[0], found.zones[-1]
    assert (best.place, worst.place) == ("above the chamber", "ahead of the front axle")
    difference = 1e3 * (time(0.5, worst.centre) - time(0.5, best.centre)) / 0.5
    assert best.worth - worst.worth == pytest.approx(difference, rel=0.05) and difference > 0.3
    plain = 1e3 * (paper.simulate(engine).finish_time - paper.simulate(engine.with_(mass_g=mass - 0.1)).finish_time) / 0.1
    assert worth.anywhere == pytest.approx(plain, rel=2e-3) and worth.finish_time == pytest.approx(paper.simulate(engine).finish_time, abs=1e-6)
    spin = engine.with_(wheel_inertia_g_cm2=engine.wheel_inertia_g_cm2 * (1 - 1e-4 / engine.rotational_kg))
    assert worth.turning == pytest.approx(1e3 * (paper.simulate(engine).finish_time - paper.simulate(spin).finish_time) / 0.1, rel=2e-3)


def test_the_gain_down_to_the_minimum(car, found):
    engine = cars.engine_car(car, 0.985, 2.25)
    gain = lightest.gained(car, 0.985, 2.25, 1e3 * found.useful)
    assert gain == pytest.approx(1e3 * (paper.simulate(engine).finish_time - paper.simulate(engine.with_(mass_g=48.0)).finish_time), abs=1e-3)


def test_a_car_below_the_minimum_gains_nothing(model):
    light = analysed(model.mesh, {**DENSITY, "body": 0.15})
    found = lightest.lightest(light, cell=1e-3)
    assert found.total < 48e-3 and found.useful == 0
    assert "g under the minimum: a lighter body only needs more ballast" in lightest.describe(light, found)


def test_a_heavy_car_can_use_every_gram(model):
    heavy = analysed(model.mesh, {**DENSITY, "wheel": 5.0})
    found = lightest.lightest(heavy, cell=1e-3)
    assert found.useful == pytest.approx(found.body - found.least) and "still be above the minimum" in lightest.describe(heavy, found)


def test_paint_covers_the_outside_only(car, model):
    """The loft before boring has the same outside, less the chamber's mouth. 0.05 mm of it weighs what docs/ideas/geometry.md says."""
    corners = np.array([(-16, 9, 5, 22), (28, 12, 4, 28), (40, 14, 3.5, 34), (98, 28.5, 3.5, 47), (111, 14, 14, 48), (157, 13, 22, 48)], float)
    skin = measure.area(known_solids.loft([tuple(c) for c in corners])[0]) - np.pi * 9.1 ** 2
    area, mass = design.paint(car, 5e-5)
    assert 1e6 * area == pytest.approx(skin, rel=1e-3) and 1e3 * mass == pytest.approx(1.2 * skin * 0.05e-3, rel=1e-3)
    assert 1e4 * area == pytest.approx(232, abs=0.5)


def test_joints_are_the_shortest_bars():
    kept = np.zeros((40, 12, 12), bool)
    kept[2:8, 2:8, 2:8] = kept[13:20, 2:8, 2:8] = kept[31:38, 2:8, 2:8] = True
    assert lightest._joints(kept, 0.5) == pytest.approx(0.5 * (5 + 11)) and lightest._joints(kept[:10], 0.5) == 0


# --- seams and holes ----------------------------------------------------------------------

def cracked(mesh, half, width):
    """The box's roof cut along y = half and its two sides moved apart by `width` (m): the same body with a crack in its roof."""
    points, faces = mesh.vertices, mesh.faces
    roof = np.flatnonzero((np.abs(points[faces][:, :, 2] - BOX[2][1] * 1e-3) < 1e-9).all(axis=1))
    sides = [measure.clip(points[faces[roof]], (0, side, 0), side * half) for side in (1, -1)]
    sides[0][np.abs(sides[0][:, :, 1] - half) < 1e-9, 1] += width
    loose = np.concatenate(sides)
    loose = loose[np.linalg.norm(np.cross(loose[:, 1] - loose[:, 0], loose[:, 2] - loose[:, 0]), axis=1) > 1e-12]
    rest = mesh.part(~np.isin(np.arange(len(faces)), roof))
    corners = np.concatenate([rest.vertices, loose.reshape(-1, 3)])
    whole = meshes._unique_points(np.round(corners, 9), np.concatenate([rest.faces, np.arange(3 * len(loose)).reshape(-1, 3) + len(rest.vertices)]))
    return Mesh(*whole, names=("body",))


@pytest.fixture(scope="module")
def box(boxed):
    return next(b.mesh for b in boxed.bodies if b.role == "body")


def with_body(geometry, mesh):
    """The car with another body surface, as split() would hand it over."""
    bodies = [replace(b, mesh=mesh, closed=False, moments=measure.moments(mesh)) if b.role == "body" else b for b in geometry.bodies]
    return replace(geometry, bodies=bodies)


def test_a_hairline_crack_is_accepted_with_its_volume_error(boxed, box):
    """10 micrometres wide and as long as the roof, exactly on a plane of cell centres: every ray of that plane falls through it.

    At both ends the roof's rim has a corner more than the wall below it, as in many CAD files: 2 x 56 mm of edge that fit without a gap."""
    torn, width = cracked(box, 0.25e-3, 1e-5), 1e-5
    seen, length = lightest.seams(torn), 1e-3 * (np.ptp(BOX[0]) + 2 * np.ptp(BOX[1]))
    assert lightest.seams(box) is None and seen.edges >= 2
    assert seen.length == pytest.approx(2 * length, rel=1e-3) and seen.width == pytest.approx(width, rel=0.1)
    lost = abs(measure.moments(torn).volume - measure.moments(box).volume)
    assert 0 < lost < seen.volume < 0.01 * measure.moments(box).volume
    whole, found = lightest.lightest(boxed), lightest.lightest(with_body(boxed, torn))
    assert (found.kind == whole.kind).all() and found.must_stay == whole.must_stay
    note = next(note for note in found.notes if "hairline seams, not holes" in note)
    assert f"at most {100 * seen.volume / measure.moments(torn).volume:.1g} %" in note
    assert not any("open edges" in note for note in whole.notes)


def test_what_the_open_edges_say_is_the_winding_number(box):
    """The fraction from the edges alone against the solid angles of every face."""
    rng, torn = np.random.default_rng(5), cracked(box, 0.25e-3, 4e-3)
    points = rng.uniform(*(1e-3 * np.array(BOX).T + ((-5e-3,), (5e-3,))), (40, 3))
    edge, _, forward, low, high, _ = meshes._edge_table(torn.faces)
    once = np.isin(edge, np.flatnonzero(np.bincount(edge) == 1))
    start, end = np.where(forward, low, high)[once], np.where(forward, high, low)[once]
    exact = meshes.inside(torn, points)
    part = lightest._fraction(points, torn.vertices[start], torn.vertices[end], np.ones(len(start)))
    assert np.abs(exact - np.round(exact)).max() > 0.02
    apart = part - exact
    assert np.abs(apart - np.round(apart)).max() < 1e-9


def test_real_holes_are_refused(boxed, box):
    """A wide crack, one lost triangle, two holes that cancel in the volume, and a hole with a ragged rim of tiny triangles."""
    with pytest.raises(ValueError, match="holes.*mm across"):
        lightest.lightest(with_body(boxed, cracked(box, 0.25e-3, 0.3e-3)))
    lost = np.ones(len(box.faces), bool)
    lost[3] = False
    with pytest.raises(ValueError, match="surface has holes"):
        lightest.lightest(with_body(boxed, box.part(lost)))
    vectors, centre = box.area_vectors, box.triangles.mean(axis=1)
    flank = [int(np.argmax(side * vectors[:, 1])) for side in (1, -1)]          # the same area on both sides: the volume stays
    pair = ~np.isin(np.arange(len(box.faces)), flank)
    assert np.linalg.norm(vectors[~pair].sum(axis=0)) < 1e-3 * np.linalg.norm(vectors[~pair], axis=1).sum() and np.ptp(centre[~pair][:, 1]) > 0.05
    with pytest.raises(ValueError, match="surface has holes"):
        lightest.lightest(with_body(boxed, box.part(pair)))
    rng, n = np.random.default_rng(7), 60
    grid = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"), axis=-1).reshape(-1, 2) * 0.1e-3
    inner = ((grid > 1e-9) & (grid < n * 0.1e-3 - 1e-9)).all(axis=1)
    grid[inner] += rng.uniform(-3e-5, 3e-5, (inner.sum(), 2))
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    faces = np.concatenate([np.stack([corner, corner + n + 1, corner + n + 2], axis=1), np.stack([corner, corner + n + 2, corner + 1], axis=1)])
    sheet = Mesh(np.column_stack([grid, np.zeros(len(grid))]), faces)
    lid = known_solids.loft([(0.0, 3e-3, 0.0, 5e-3), (6e-3, 3e-3, 0.0, 5e-3)])[0].placed(offset=(0, 3e-3, 0))
    top = (np.abs(lid.triangles[:, :, 2] - 5e-3) < 1e-9).all(axis=1)
    middle = sheet.triangles.mean(axis=1)[:, :2]
    ragged = np.linalg.norm(middle - 3e-3, axis=1) + rng.uniform(0, 2e-4, len(middle)) > 1e-3
    fine = merged([lid.part(~top), sheet.part(ragged).placed(offset=(0, 0, 5e-3))])
    seen = lightest.seams(fine)
    assert seen.width > lightest.HAIRLINE


# --- what a cutter can reach --------------------------------------------------------------

@pytest.fixture(scope="module")
def cut(boxed, worth):
    found = lightest.lightest(boxed)
    return found, pockets.pockets(boxed, found, worth=worth)


def test_pockets_leave_walls_and_every_rule(boxed, cut):
    found, chosen = cut
    taken = np.sum([p.cells for p in chosen], axis=0)
    solid = found.kind != lightest.AIR
    assert taken.max() == 1 and not (taken[found.kind != lightest.SPARE]).any()           # no cell twice, none that must stay
    x, y, z = np.meshgrid(*(1e3 * (found.origin[k] + (np.arange(n) + 0.5) * found.cell) for k, n in enumerate(solid.shape)), indexing="ij", sparse=True)
    below = np.any([p.cells for p in chosen if p.side == "below"], axis=0)
    left = np.min(np.broadcast_arrays(x + 16, 157 - x, y + 28, 28 - y, 47 - z), axis=0)[below]
    assert 3.0 <= left.min() < 3.51 and (z + 0 * x + 0 * y)[below].min() < 5.5                # 3 mm to every outside but the floor, where it opens
    before = int(round(-found.origin[0] / found.cell))
    remains = solid & (taken == 0)
    assert rules.cargo_spare(remains[before:before + 260], found.cell).max() >= 0
    assert lightest.label(remains, np.ones((3, 3, 3)))[1] == 1
    # Nothing opens in the air above or beside the car unless another part covers it.
    assert all(p.side == "below" or p.covered == 1 for p in chosen) and any(p.side == "below" for p in chosen)


def test_a_pocket_in_a_block_has_its_textbook_volume():
    """A plain block of 40 x 30 x 20 mm, open below: (40 - 2 w)(30 - 2 w)(20 - w), less the corners that a round cutter leaves."""
    solid = np.zeros((84, 64, 44), bool)
    solid[2:82, 2:62, 2:42] = True
    cells, covered = pockets._reach(solid, solid, np.zeros_like(solid), 2, 1, 3e-3, 3e-3, 0.5e-3, True)
    assert float(cells.sum()) * 0.125 == pytest.approx(34 * 24 * 17 - 4 * (1 - np.pi / 4) * 1.5 ** 2 * 17, rel=0.004) and not covered.any()
    assert cells[42, 32, 2] and not cells[42, 32, 36:].any()
    shut = pockets._reach(solid, solid, np.zeros_like(solid), 2, 1, 3e-3, 3e-3, 0.5e-3, False)[0]
    lid = np.zeros_like(solid)
    lid[20:60, 20:40, :2] = True
    behind, hidden = pockets._reach(solid, solid, lid, 2, 1, 3e-3, 3e-3, 0.5e-3, False)
    assert not shut.any() and (behind == hidden).all() and behind.any() and not behind[~lid.any(axis=2)].any()
    above = pockets._reach(solid, solid, np.zeros_like(solid), 2, -1, 3e-3, 3e-3, 0.5e-3, True)[0]
    assert (above[:, :, ::-1] == cells).all()


def lidded(geometry, x, length, width):
    """The boxed car with a plate of 1 mm on its roof."""
    plate = known_solids.loft([(x, width / 2, 47, 48), (x + length, width / 2, 47, 48)])[0]
    mesh = Mesh(plate.vertices * 1e-3, plate.faces, names=("lid",))
    return replace(geometry, bodies=[*geometry.bodies, cars.Body("lid", "part", mesh, True, measure.moments(mesh), 0.0, 1000.0)])


def test_pockets_from_two_sides_keep_a_wall_between_them(boxed, cut):
    """A lid over the cargo lets the cutter in from above, beside pockets that come from below."""
    found, _ = cut
    chosen = pockets.pockets(lidded(boxed, 1e3 * found.cargo[0], 60, 40), found)
    above, below = (np.any([p.cells for p in chosen if p.side == side], axis=0) for side in ("above", "below"))
    away = distance_transform_edt(~below) * found.cell
    assert above.sum() > 1000 and away[above].min() >= 3e-3
    assert all(p.covered == 1 for p in chosen if p.side == "above")


def test_nothing_is_cut_under_the_halo(boxed, cut):
    """A part of 50 x 25 mm is the halo; one of 48 x 25 mm is not."""
    found, chosen = cut
    x, y = (found.origin[k] + (np.arange(found.kind.shape[k]) + 0.5) * found.cell for k in (0, 1))
    under = ((x > 0) & (x < 50e-3))[:, None] & (np.abs(y) < 12.5e-3)
    cells = lambda length: np.any([p.cells for p in pockets.pockets(lidded(boxed, 0, length, 25), found)], axis=0)
    assert np.any([p.cells for p in chosen], axis=0)[under].any() and cells(48)[under].any() and not cells(50)[under].any()
    assert (pockets.under_halo(lidded(boxed, 0, 50, 25), found).any(axis=2) == under).all()


def test_balance_after_a_pocket_by_moments_about_the_rear_axle(boxed, cut):
    found, chosen = cut
    p = chosen[0]
    grams, x = 1e3 * found.density * p.moments.volume, p.moments.centre[0]
    lighter = pockets.without(boxed, [(p, 0.5)])
    assert 1e3 * (boxed.mass_properties[0] - lighter.mass_properties[0]) == pytest.approx(0.5 * grams)
    change = lighter.axle_loads()[0] - boxed.axle_loads()[0]
    assert change == pytest.approx(-GRAVITY * 0.5e-3 * grams * (0.130 - x) / 0.130, rel=1e-6)
    assert change == pytest.approx(pockets.front_axle(boxed, x) * 0.5e-3 * grams, rel=1e-9)
    plan = pockets.first(chosen, found.density, 1e-3)
    assert sum(share * found.density * q.moments.volume for q, share in plan) == pytest.approx(1e-3)
    from_the_tail = pockets.first(pockets.tail_first(chosen), found.density, 1e-3)
    assert pockets.without(boxed, from_the_tail).axle_loads()[0] >= pockets.without(boxed, plan).axle_loads()[0]


def test_the_picture_counts_the_same_grams_and_names_no_part(boxed, cut, monkeypatch):
    from sim4stem.figures import grams
    found, chosen = cut
    drawn = []
    monkeypatch.setattr(grams, "save", lambda figure, path: drawn.append(figure))
    grams.grams(boxed, found, chosen, 14.0, None)
    texts = [text.get_text() for text in drawn[0].findobj(grams.plt.Text)]
    total = 1e3 * found.density * sum(p.moments.volume for p in chosen)
    assert any(text.startswith(f"{total:.1f} of the {1e3 * found.useful:.1f} g too many") for text in texts)
    assert not any(body.name and body.name in text for body in boxed.bodies for text in texts if body.name not in ("body", "rear wing"))
    grams.plt.close(drawn[0])
    kind = grams._classes(boxed, found, chosen)
    assert (kind == 4).sum() == sum(p.cells.sum() for p in chosen) and ((kind == 0) == (found.kind == lightest.AIR)).all()


# --- what is refused or noted -------------------------------------------------------------

def test_a_body_without_room_for_the_cargo_is_refused():
    narrow = analysed(known_solids.build(replace(known_solids.Shape(), pod_half_width=24.0)).mesh)
    with pytest.raises(ValueError, match=r"does not fit in this body \(T4.2\): it is 3.5 mm too narrow"):
        lightest.lightest(narrow)


def test_other_impossible_input_is_refused(model, car):
    for wall in (3.0, 0.0, -1e-3, float("nan"), 0.02):
        with pytest.raises(ValueError, match="wall of .* is not possible"):
            lightest.lightest(car, wall=wall)
    pieces = pieces_of(model.mesh)
    whole, _ = known_solids.loft([(-0.016, 0.009, 0.005, 0.022), (0.156, 0.028, 0.022, 0.048)])
    unbored = {**pieces, "body": Mesh(whole.vertices, whole.faces, names=("body",))}
    with pytest.raises(ValueError, match="No cartridge chamber"):
        lightest.lightest(analysed(merged(unbored.values())))
    torn = {**pieces, "body": pieces["body"].part(np.arange(len(pieces["body"].faces)) != 3)}
    with pytest.raises(ValueError, match="holes"):
        lightest.lightest(analysed(merged(torn.values())))
    with pytest.raises(ValueError, match="Air drag"):
        lightest.worth(car, 985.0, 2.25)
    # A density for a role the file lacks is harmless; a weighed mass that belongs to no body would be lost without a word.
    without = merged(part for name, part in pieces.items() if not name.startswith("axle"))
    assert analysed(without).mass_properties[0] < car.mass_properties[0]
    with pytest.raises(ValueError, match="No body is called axle"):
        cars.analyse(without, unit="m", density=DENSITY, weighed={"axle": 0.5})


def test_a_flat_body_fails_the_cargo_rule_without_a_crash(boxed):
    flat, _ = known_solids.loft([(0, 0.030, 0.005, 0.013), (0.150, 0.030, 0.005, 0.013)])
    assert rules.virtual_cargo(flat, 0.130) == -np.inf


def test_a_thin_chamber_wall_and_missing_axles_are_noted(model, car, found):
    assert found.notes == []
    pieces = pieces_of(model.mesh)
    body = pieces["body"]
    points = body.vertices.copy()
    points[(np.abs(points[:, 0] - 0.157) < 1e-9) & (np.abs(np.abs(points[:, 1]) - 0.013) < 1e-9), 1] *= 10.5 / 13
    pieces["body"] = Mesh(points, body.faces, body.labels, body.names)
    for name in list(pieces):
        if name.startswith("axle"):
            pieces.pop(name)
    thin = lightest.lightest(analysed(merged(pieces.values())))
    assert any("are not there today" in note for note in thin.notes)
    assert sum("axle. One of 3 mm from wheel to wheel was assumed" in note for note in thin.notes) == 2
    # Without drawn axles the front one runs through the body, which is 10.1 mm wide on each side there; its sleeve is all foam.
    x = 1e3 * (thin.origin[0] + (np.arange(thin.kind.shape[0]) + 0.5) * thin.cell)
    front = float((thin.kind[np.abs(x) < 6] == lightest.SEAT_CELL).sum()) * 0.125
    assert front == pytest.approx(np.pi * (4.5 ** 2 - 1.5 ** 2) * 2 * (9 + 3 * 16 / 44), rel=0.03)


def test_command_line(tmp_path, model, capsys):
    write_stl(model.mesh, tmp_path / "car.stl", 1e3)
    file = str(tmp_path / "car.stl")
    density = [word for name, value in DENSITY.items() for word in ("--density", f"{name}={value}")]
    assert main(["lightest", file, *density, "--drag", "0.985", "--incline", "2.25"]) == 0
    text = capsys.readouterr().out
    assert "What a 3 mm cutter can take" in text and "The other parts" in text
    assert "5.91 g   19 % of today" in text and "1.52 g are worth taking out, 13.9 ms" in text and "Not known here:" in text and "strength" in text
    assert main(["lightest", file, "--wall", "2"]) == 0
    text = capsys.readouterr().out
    assert "cutter can take" not in text and "axle seats, 2 mm (assumed)" in text and "Whole car     unknown" in text and "No times" in text
    with pytest.raises(SystemExit) as stop:
        main(["lightest", "--density", "body=0.16"])                # your own car is weighed already
    assert stop.value.code == 2 and "belong to a file" in capsys.readouterr().err
    for words in (["--wall", "0.003"], ["--density", "body=190"], ["--drag", "-1", "--incline", "2"]):
        with pytest.raises(SystemExit) as stop:
            main(["lightest", file, *density, *words])
        assert stop.value.code == 2
