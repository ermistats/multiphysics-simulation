# © 2026 Ermis Tatsis. All rights reserved.
"""Bending a car's own surface: what must stay, what may not touch, and what a slider does, against closed forms and the mesh itself.

The car is the measuring piece of known_solids.py. One slow test bends the user's own car, where there is one.
"""

from dataclasses import replace

import numpy as np
import pytest

import known_solids
from sim4stem.geometry import bend, own, rules
from sim4stem.geometry.bend import SLIDERS, Bend, Slider
from sim4stem.geometry.car import analyse
from sim4stem.geometry.distance import Surface
from sim4stem.geometry.mesh import Mesh, inside, merged, split

DENSITY = {"body": 0.2, "*": 1.1}


@pytest.fixture(scope="module")
def car():
    return analyse(known_solids.build().mesh, unit="m")


@pytest.fixture(scope="module")
def bent(car):
    return Bend(car, density=DENSITY)


def places(bent, count, seed=0):
    """Random sliders that do not fold the surface."""
    random = np.random.default_rng(seed)
    found = (bent.values(random.random(len(bent.limits))) for _ in range(100 * count))
    return [values for values in found if bent.squeeze(values) > bend.LEAST][:count]


def test_all_sliders_at_zero_are_the_car_itself(car, bent):
    """The same solid, although its long triangles have been cut into many."""
    same = bent.shape(bent.first)
    assert len(same.mesh.faces) > 5 * len(car.mesh.faces) and bent.grams(bent.first) == 0
    assert same.mesh.signed_volume == pytest.approx(car.mesh.signed_volume, rel=1e-12) and np.allclose(same.mesh.bounds, car.mesh.bounds, atol=1e-15)
    assert sum(b.area for b in same.bodies) == pytest.approx(sum(b.area for b in car.bodies), rel=1e-12)
    before, after = rules.check(car), rules.check(same)
    assert [one.value for one in after] == pytest.approx([one.value for one in before], abs=1e-9)


def test_a_bent_car_is_closed_and_in_as_many_pieces(car, bent):
    pieces = len(split(car.mesh)[0])
    for values in places(bent, 2):
        shells, health = split(bent.shape(values).mesh)
        assert health.closed and health.nonmanifold_edges == health.inconsistent_edges == health.reversed_bodies == 0 and len(shells) == pieces


def test_wheels_axles_and_the_chamber_keep_their_shape(car, bent):
    for values in places(bent, 1, seed=1):
        shape = bent.shape(values)
        for old, new in zip(car.bodies, shape.bodies):
            if old.role in ("wheel", "axle"):
                assert np.array_equal(old.mesh.vertices, new.mesh.vertices) and np.array_equal(old.mesh.faces, new.mesh.faces)
        chamber = [[one.value for one in rules.check(which) if one.article.startswith("T5") and "beyond" not in one.title] for which in (car, shape)]
        assert len(chamber[0]) == 6 and chamber[1] == pytest.approx(chamber[0], abs=1e-9)
        wall = shape.fixed.triangles[shape.chamber.faces].reshape(-1, 3)
        assert np.hypot(wall[:, 1], wall[:, 2] - 0.035) == pytest.approx(9.1e-3, abs=1e-9)


def test_line_guides_are_known_by_their_shape():
    """A small ring under the floor stays, whatever its name; a part as narrow on top of the car, or a wide one below, bends."""
    def part(name, y0, y1, z0, z1):
        mesh = known_solids.loft([(60, (y1 - y0) / 2, z0, z1), (62, (y1 - y0) / 2, z0, z1)])[0].placed(offset=(0, (y0 + y1) / 2, 0))
        return Mesh(1e-3 * mesh.vertices, mesh.faces, names=(name,))
    bodies = [part("x1", -2, 2, 2, 3), part("x2", -2, 2, 60, 62), part("x3", -20, 20, 2, 3), part("x4", 10, 14, 2, 3)]
    found = analyse(merged([known_solids.build().mesh, *bodies]), unit="m")
    assert {body.name for body in found.bodies if bend._kept(body)} == {b.name for b in found.bodies if b.role in ("wheel", "axle")} | {"x1"}


def test_a_slider_that_moves_a_kept_part_is_refused(car):
    with pytest.raises(ValueError, match="high would change wheel rear"):
        Bend(car, {"high": Slider("everything behind and below the chamber", 2, -1, 1, lambda m, x, y, z: bend._up(x, 100, 120) * (1 - bend._up(z, 5, 15)))})
    near = {"wall": Slider("material above the chamber", 2, -1, 1, lambda m, x, y, z: bend._hill(x, 110, 120, 130, 140) * bend._hill(z, 46, 47, 60, 70))}
    with pytest.raises(ValueError, match="wall would change the chamber"):
        Bend(car, near)


def test_nothing_that_was_apart_touches(bent):
    """Corners of every bent part are in the same other parts as before, or nearer to them than a hundredth of a millimetre both times."""
    random, shape = np.random.default_rng(2), bent.shape(places(bent, 1, seed=3)[0])
    for k in bent.moved:
        old, new = bent.car.bodies[k].mesh, shape.bodies[k].mesh
        some = random.choice(len(old.vertices), 10)
        for before, after in zip(bent.car.bodies, shape.bodies):
            apart = (np.maximum(before.mesh.bounds[0], old.bounds[0]) > np.minimum(before.mesh.bounds[1], old.bounds[1]) + 3e-3).any()
            if before.name != bent.car.bodies[k].name and not apart:
                changed = np.abs(inside(before.mesh, old.vertices[some]) - inside(after.mesh, new.vertices[some])) > 0.01
                assert all(np.abs(Surface(which.mesh).nearest(mesh.vertices[some[changed]])[0]).max() < 1e-5 for which, mesh in ((before, old), (after, new)) if changed.any())


def test_squeeze_is_the_least_jacobian(bent):
    """Against the map itself, moved by a thousandth of a millimetre at many places."""
    values = places(bent, 1, seed=4)[0]
    numbers = np.array(list(values.values()))
    axis = np.array([one.axis for one in SLIDERS.values()])

    def moved(points):
        share = bent.shares(1e-3 * points)
        out = points.copy()
        for k in range(3):
            out[:, k] += (numbers[axis == k] @ share[axis == k]) * (np.sign(points[:, 1]) if k == 1 else 1)
        return out
    low, high = 1e3 * np.array(bent.car.mesh.bounds)
    points = low + np.random.default_rng(5).random((200_000, 3)) * (high - low)
    slopes = np.stack([(moved(points + 5e-4 * np.eye(3)[k]) - moved(points - 5e-4 * np.eye(3)[k])) / 1e-3 for k in range(3)], axis=2)
    assert bent.squeeze(values) == pytest.approx(np.linalg.det(slopes).min(), abs=0.03)


def test_a_fold_is_refused(car):
    steep = {"steep": Slider("", 0, -30, 30, lambda m, x, y, z: bend._up(y, 20, 22) * bend._hill(x, 30, 60, 60, 90))}
    found = Bend(car, steep).room({"steep": 28.0})
    assert list(found) == ["the surface would fold"] and found["the surface would fold"] == pytest.approx(1 - 28 * 1.25 / 30 - bend.LEAST, abs=0.02)


def test_sliders_move_what_they_say(car, bent):
    """Ends of the parts, from the ramps written out by hand: 1.25 t^2 / 0.4 up to t = 0.2, 1.25 (t - 0.1) up to t = 0.8."""
    def edge(name, part, side, axis, **where):
        body = next(b for b in bent.shape({**bent.first, name: bent.limits[name][side]}).bodies if b.name == part)
        return 1e3 * body.mesh.bounds[1][axis]
    # The body is widest, 28.5 mm, at x = 98: the ramp back begins at 130 - 14.2 - 20 = 95.8 and is 16 long.
    assert edge("side_width", "body", 1, 1) == pytest.approx(28.5 + 3 * (1 - 1.25 * (2.2 / 16) ** 2 / 0.4), abs=0.02)
    # The end plate ends at x = -21, y = 33.2 and z = 19, before the ramp of 20 mm along the car has ended at -19.2.
    along, up = 1 - 1.25 * (1.8 / 20) ** 2 / 0.4, 1.25 * (0.2 / 4.7) ** 2 / 0.4
    assert edge("front_ramp", "front end plate right", 1, 2) == pytest.approx(19 + 2.5 * along * up, abs=0.02)
    # Behind x = 14.2 + 16 the underside, 3.5 to 4 mm above the track, rises by the whole 8 mm but for the first of 16 mm of ramp.
    raised = bent.shape({**bent.first, "side_floor": 8.0}).bodies[bent.moved[0]].mesh.vertices * 1e3
    under = raised[(raised[:, 0] > 60) & (raised[:, 0] < 100), 2].min()
    assert under == pytest.approx(3.5 + 8 * (1 - 1.25 * (1.0 / 15.96) ** 2 / 0.4), abs=0.02)
    # The top of the body before the chamber, 47 to 48 mm high, sinks by 9 mm where the ramp along the car lets it.
    flat = [body[(np.abs(body[:, 0] - 74) < 2)][:, 2].max() for body in (bent.car.bodies[bent.moved[0]].mesh.vertices * 1e3, bent.shape({**bent.first, "back_height": -9.0}).bodies[bent.moved[0]].mesh.vertices * 1e3)]
    assert flat[1] < flat[0] - 4
    assert edge("nose", "nose", 1, 2) == pytest.approx(22, abs=0.02) and edge("tail_length", "body", 1, 0) == pytest.approx(157, abs=0.02)


def test_mass_is_that_of_the_mesh(bent):
    for values in places(bent, 2, seed=6):
        shape = bent.shape(values)
        true = sum(DENSITY.get(new.name, DENSITY["*"]) * 1e6 * (new.mesh.signed_volume - old.mesh.signed_volume) for old, new in zip(bent.car.bodies, shape.bodies))
        assert abs(true) > 1e-3 and bent.grams(values) == pytest.approx(true, abs=1e-9)
    many = {name: np.full(4, value) for name, value in values.items()}
    assert bent.grams(many) == pytest.approx(np.full(4, true), abs=1e-9)


def test_long_edges_follow_the_curve(bent):
    """The middle of every edge lies where the map puts it, within a few hundredths of a millimetre for a single slider."""
    for name, (low, high) in bent.limits.items():
        shape = bent.shape({**bent.first, name: high})
        k = bent.moved[0]
        old, new = bent.car.bodies[k].mesh, shape.bodies[k].mesh
        middle = [mesh.triangles[:, :2].mean(axis=1) for mesh in (old, new)]
        far = high * bent.shares(middle[0])[list(bent.limits).index(name)]
        assert np.abs(1e3 * np.linalg.norm(middle[1] - middle[0], axis=1) - far).max() < 1.5 * bend.TOLERANCE


LONG = {"long": Slider("foremost point, forwards", 0, -6, 6, lambda m, x, y, z: 1 - bend._up(x, -40, -18))}


def test_a_broken_rule_is_refused_and_an_old_fault_may_not_grow(car):
    """The nose reaches 36 mm ahead of plane A and the limit is 40."""
    sound = Bend(car, LONG)
    title = "T8.2 nose overhang from plane A"
    assert sound.room({"long": -3.0})[title] == pytest.approx(1.0) and sound.room({"long": -5.0})[title] == pytest.approx(-1.0)
    faulty = Bend(sound.shape({"long": -5.0}), LONG)
    assert min(faulty.room({"long": 0.0}).values()) >= 0 and faulty.room({"long": -0.5})[title] < 0 < faulty.room({"long": 0.5})[title]
    before, after = (rules.check(faulty.shape({"long": value})) for value in (0.0, -0.5))
    assert bend.worse(before, before) == [] and [line[:4] for line in bend.worse(before, after)] == ["T8.2"] and bend.worse(after, before) == []


def test_the_car_leaves_the_memory_and_comes_back(car, tmp_path):
    bent = Bend(car, density=DENSITY, tolerance=0.5)
    values = places(bent, 1, seed=8)[0]
    before, squeeze = bent.shape(values).mesh, bent.squeeze(values)
    with bent.aside():
        assert hasattr(bent, "car")                                     # it is kept nowhere, so it has to stay
    bent.keep(tmp_path / "car.pkl")
    with pytest.raises(KeyboardInterrupt), bent.aside():
        assert not hasattr(bent, "car") and "_slopes" not in bent.__dict__
        raise KeyboardInterrupt
    after = bent.shape(values).mesh
    assert np.array_equal(after.vertices, before.vertices) and np.array_equal(after.faces, before.faces) and after.faces.dtype == before.faces.dtype
    assert bent.squeeze(values) == squeeze and [path.name for path in tmp_path.iterdir()] == ["car.pkl"]


def test_a_kept_car_is_used_until_the_file_changes(car, tmp_path):
    """The densities are not part of it: a new weight needs no new analysis."""
    asked = []

    def source():
        asked.append(1)
        return car
    sliders = {"side_width": SLIDERS["side_width"]}
    first = Bend.ready(tmp_path / "car.pkl", source, "one", {"*": 1.0}, sliders)
    again = Bend.ready(tmp_path / "car.pkl", source, "one", {"*": 2.0}, sliders)
    assert len(asked) == 1 and again.grams({"side_width": 3.0}) == pytest.approx(2 * first.grams({"side_width": 3.0})) and first.grams({"side_width": 3.0}) > 0.1
    assert again.room({"side_width": 2.0}) == first.room({"side_width": 2.0})
    Bend.ready(tmp_path / "car.pkl", source, "two", {"*": 1.0}, sliders)
    assert len(asked) == 2


def test_a_slider_is_known_by_what_it_does(bent):
    marks = [bent.marks_of(name) for name in SLIDERS]
    assert len(set(marks)) == len(marks)
    wider = replace(bent.sliders["nose"], low=-5.0)
    other = replace(wider, share=lambda m, x, y, z: 0.99 * SLIDERS["nose"].share(m, x, y, z))
    before = bent.sliders
    try:
        bent.sliders = {"nose": wider, "other": other, "across": replace(wider, axis=0)}
        assert bent.marks_of("nose") == marks[list(SLIDERS).index("nose")] and len({bent.marks_of(name) for name in bent.sliders}) == 3
    finally:
        bent.sliders = before


def test_places_and_values_go_back_and_forth(bent):
    assert bent.place(bent.first) == pytest.approx([-low / (high - low) for low, high in bent.limits.values()])
    values = bent.values(np.linspace(0, 1, len(bent.limits)))
    assert bent.values(bent.place(values)) == values and values["front_ramp"] == -5 and values[list(values)[-1]] == bent.limits[list(values)[-1]][1]


@pytest.mark.slow
def test_your_own_car_can_be_bent_and_gets_no_worse():
    try:
        mine = own.own_car()
    except FileNotFoundError:
        pytest.skip("no car in private/")
    bent = Bend(mine, density={"*": 0.5})
    before = rules.check(mine)
    for values in places(bent, 40, seed=7):
        if min(bent.room(values).values()) >= 0:
            break
    assert bend.worse(before, rules.check(bent.shape(values))) == []
