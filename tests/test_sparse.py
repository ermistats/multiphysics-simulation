# © 2026 Ermis Tatsis. All rights reserved.
"""The sparse wind tunnel: walls cut from triangles, seams of any shape, friction with an exact answer, checkpoints."""

import numpy as np
import pytest

from sim4stem.cfd import surface
from sim4stem.cfd.lattice import DIRECTIONS
from sim4stem.geometry.mesh import Mesh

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


def ball(radius, centre=(0.0, 0.0, 0.0), subdivisions=5):
    trimesh = pytest.importorskip("trimesh")
    made = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return Mesh(np.asarray(made.vertices) + centre, np.asarray(made.faces))


def slab(low, high):
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * (np.array(high) - low) + low
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return Mesh(corners, faces)


def joined(*meshes):
    count = np.cumsum([0] + [len(m.vertices) for m in meshes])
    return Mesh(np.concatenate([m.vertices for m in meshes]), np.concatenate([m.faces + n for m, n in zip(meshes, count)]),
                np.repeat(np.arange(len(meshes)), [len(m.faces) for m in meshes]))


def cut(mesh, size=40, **settings):
    parts = tuple(surface.Part(str(k)) for k in range(mesh.labels.max() + 1))
    return surface.cut(surface.Body(mesh, parts), np.zeros(3), 1.0, (0, 0, 0), (size,) * 3, **settings)


# --- walls -----------------------------------------------------------------------------------------

def test_walls_of_a_ball_are_where_the_ball_is():
    radius, centre = 10.3, np.array([20.13, 20.41, 20.77])
    found = cut(ball(radius, centre, 7))            # 7: the facets of a coarser ball lie further inside it than the limit below
    place = np.stack(np.indices((40,) * 3), axis=-1) + 0.5 - centre
    assert (found.solid == (np.linalg.norm(place, axis=-1) < radius)).all()
    owner = np.repeat(np.arange(len(found.cells)), np.diff(found.first))
    start, c = found.cells[owner] + 0.5 - centre, DIRECTIONS[found.q]
    a, b = (c * c).sum(axis=1), (start * c).sum(axis=1)
    exact = (-b - np.sqrt(np.maximum(b * b - a * ((start * start).sum(axis=1) - radius ** 2), 0))) / a
    off = np.abs(np.clip(exact, surface.LEAST, 1) - found.share)
    assert np.quantile(off, 0.99) < 2e-3 and off.max() < 0.03          # the largest where a link only grazes the ball
    assert (found.normal * (start + exact[:, None] * c)).sum(axis=1) / radius == pytest.approx(1, abs=1e-3)
    away = np.linalg.norm(found.cells + 0.5 - centre, axis=1) - radius
    assert np.quantile(np.abs(found.distance - away)[away > 0.1], 0.95) < 0.04


def test_walls_of_a_box_turned_by_odd_angles_are_its_planes():
    """Flat faces have no facets, so this is the error of the cutting alone: the shift that keeps faces off the cells' centres."""
    turn, centre, half = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0], np.array([20.13, 20.41, 20.77]), np.array([8.0, 6.0, 5.0])
    turn = turn * np.sign(np.linalg.det(turn))
    box = slab(-half, half)
    found = cut(Mesh(box.vertices @ turn.T + centre, box.faces))
    start = (np.repeat(found.cells, np.diff(found.first), axis=0) + 0.5 - centre) @ turn
    along = DIRECTIONS[found.q] @ turn
    exact = np.minimum((-half - start) / along, (half - start) / along).max(axis=1)
    off = np.abs(np.clip(exact, surface.LEAST, 1) - found.share)
    assert np.median(off) < 2e-4 and np.quantile(off, 0.99) < 2e-3 and off.max() < 0.02


def test_every_link_into_a_solid_has_a_wall():
    found = cut(ball(9.7, (20.2, 19.9, 20.4)))
    held = {(*cell, q) for cell, q in zip(np.repeat(found.cells, np.diff(found.first), axis=0).tolist(), found.q.tolist())}
    for q in range(27):
        if q != 13:
            beyond = np.roll(found.solid, tuple(-DIRECTIONS[q]), (0, 1, 2))
            assert all((*cell, q) in held for cell in np.argwhere(~found.solid & beyond).tolist())


def test_a_sheet_thinner_than_a_cell_stays_a_wall():
    found = cut(slab((5, 5, 10.3), (30, 30, 10.4)))
    down, up = found.q == 12, found.q == 14
    assert not found.solid.any() and found.thin.all()
    assert found.share[up] == pytest.approx(0.8, abs=1e-3) and set(np.repeat(found.cells[:, 2], np.diff(found.first))[up]) == {9}
    assert found.share[down] == pytest.approx(surface.LEAST) and set(np.repeat(found.cells[:, 2], np.diff(found.first))[down]) == {10}


def test_air_shut_in_by_a_solid_or_by_a_sheet_is_not_air():
    shell = joined(ball(12, (20, 20, 20)), Mesh(ball(9, (20, 20, 20)).vertices, ball(9, (20, 20, 20)).faces[:, ::-1]))
    assert cut(shell).solid.sum() == pytest.approx(4 / 3 * np.pi * 12 ** 3, rel=0.01)
    walls = [slab((10, 10, z), (20, 20, z + 0.05)) for z in (10.3, 19.6)] + [slab((10, y, 10), (20, y + 0.05, 20)) for y in (10.3, 19.6)]
    box = joined(*walls, *[slab((x, 10, 10), (x + 0.05, 20, 20)) for x in (10.3, 19.6)])
    assert cut(box).solid[11:19, 11:19, 11:19].all() and not cut(box).solid[25:].any()


def test_the_contact_patch_ends_at_the_tread():
    """It once went on above a thin rim, into the wheel, and shut in a tube of air between a turning and a still wall."""
    patch = surface.Contact(x=0.0, radius=14.25, low=-5.0, high=5.0, part=0)
    x, y, z = np.meshgrid(np.arange(-6, 6, 0.1), [0.0, 5.2], np.arange(0.05, 3, 0.1), indexing="ij")
    held = patch.mask(x, y, z, 0.25)
    tread = 14.25 - np.sqrt(14.25 ** 2 - x ** 2)
    assert held[:, 0].any() and not held[:, 1].any() and (z < tread)[held].all() and tread[held].max() < 0.25
    assert held[(tread < 0.24) & (z < tread) & (y == 0)].all()


def test_a_wall_without_air_shows_no_values():
    """Under a wheel the shut wedge once borrowed the pressure of the open tread beside it, and the pictures showed ragged patches."""
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-10, 0) + 0.5, np.arange(20) + 0.5, indexing="ij"))
    n = len(x)
    foot, up, ones = np.column_stack([x, y, 0 * x]), np.tile([0.0, 0.0, 1.0], (n, 1)), np.ones(n)
    skin = surface.Skin(foot, up, np.zeros(n, int), 0.5 * ones, 0.3 * ones, 0 * ones, ones, 0 * up, 0 * up, 0 * up, ones, 1.0)
    points = np.column_stack([np.linspace(-9, 9, 181), np.full(181, 10.2), np.zeros(181)])
    cp = skin.onto(points, np.tile([0.0, 0.0, 1.0], (181, 1)))["cp"]
    assert cp[points[:, 0] < -0.2] == pytest.approx(0.3) and np.isnan(cp[points[:, 0] > 0.9]).all()


def test_faces_through_cell_centres_are_decided_the_same_way_along_every_link():
    """CAD is drawn in round numbers. Unshifted, a face at a cell's centre was cut by some of its links and missed by others."""
    found = cut(slab((8.5, 8.5, 8.5), (24.5, 24.5, 24.5)))
    straight = np.abs(DIRECTIONS[found.q]).sum(axis=1) == 1
    middle = np.all([(c > 11) & (c < 21) for c in np.repeat(found.cells, np.diff(found.first), axis=0).T], axis=0).sum()
    assert found.solid.sum() in (15 ** 3, 16 ** 3, 17 ** 3) and middle == 0 and straight.any()


# --- the grid ---------------------------------------------------------------------------------------

def vortex(n, shape, speed_at_16=0.08, reynolds=50.0, repay=1.0):
    """Relative error of a decaying vortex in each level; the finer one covers a box, an L or a ring."""
    from sim4stem.cfd.sparse import GHOST, Region, SparseLattice, _view
    speed, k = speed_at_16 * 16 / n, 2 * np.pi / n
    viscosity, b = speed * n / reynolds, n // 8
    mask = np.zeros((2 * b, 4, 2 * b), bool)
    mask[b // 2:-b // 2, :, b // 2:-b // 2] = True
    if shape == "L":
        mask[b:, :, b:] = False
    if shape == "ring":
        mask[b - 1:b + 1, :, b - 1:b + 1] = False
    lattice = SparseLattice((b, 2, b), viscosity, regions=[Region(np.zeros(3, int), mask)], repay=repay)

    def flow(x):
        a, c = x[:, 0] * k, x[:, 2] * k
        return speed * np.stack([-np.cos(a) * np.sin(c), 0 * a, np.sin(a) * np.cos(c)], axis=1), -0.75 * speed ** 2 * (np.cos(2 * a) + np.cos(2 * c))
    lattice.set_state(flow)
    steps = int(round(1 / (2 * viscosity * k * k)))
    lattice.run(steps, 50)
    errors = []
    for level in lattice.levels:
        index = np.flatnonzero(_view(level.flags, np.uint8) < GHOST)
        exact = flow((level.cells(index) + 0.5) / 2 ** level.depth)[0] * np.exp(-2 * viscosity * k * k * (steps - 1))        # `look` sees the air before the last collision
        errors.append(np.linalg.norm(lattice.look(level, index)[0] - exact) / np.linalg.norm(exact))
    return errors


@on_gpu
def test_seams_round_a_box_are_second_order_and_those_of_the_nested_grids():
    from sim4stem.cfd.validation import nested_vortex
    coarse, fine = vortex(32, "box"), vortex(64, "box")
    assert np.all(np.log2(np.divide(coarse, fine)) > 1.9) and max(fine) < 2.1e-3             # 0.19 and 0.15 %
    assert vortex(64, "box", repay=None) == pytest.approx(nested_vortex(64), rel=0.02)          # nothing repaid: the old seams


@on_gpu
@pytest.mark.parametrize("shape", ["L", "ring"])
def test_seams_with_inner_corners(shape):
    assert max(vortex(64, shape)) < 2.4e-3                  # 0.21 % at most


@on_gpu
@pytest.mark.parametrize("cells, most", [(8, 3e-3), (16, 3e-4)])
def test_diffusion_is_fourth_order_in_thin_air(cells, most):
    """A small shear wave along an axis, with the rates that the car's air uses (omega above 1.75): how fast it dies gives the viscosity.

    It reads -0.17 and -0.003 % here, as exact analysis of the collision gives. With twice the right coefficient of three
    fourth-order cumulants, as it once was, it read 10.6 and 3.9 % too high. A large wave would wake the limiter.
    """
    from sim4stem.cfd.sparse import SparseLattice
    viscosity, wave = 0.02, 2 * np.pi / cells
    lattice = SparseLattice((cells // 8, 1, 1), viscosity)
    lattice.set_state(lambda x: (np.column_stack([0 * x[:, 0], 3e-4 * np.sin(wave * x[:, 0]), 0 * x[:, 0]]), 0.0))
    level, half = lattice.levels[0], round(0.7 / (viscosity * wave ** 2))
    index = np.arange(level.count * 512)
    shape, seen = np.sin(wave * (level.cells(index)[:, 0] + 0.5)), []
    for steps in (half, 2 * half):                          # after the start has died out
        lattice.run(steps, steps)
        seen.append((lattice.look(level, index)[0][:, 1].astype(float) * shape).sum())
    assert abs(np.log(seen[0] / seen[1]) / (2 * half) / (viscosity * wave ** 2) - 1) < most


@on_gpu
@pytest.mark.parametrize("sign", [1, -1])
def test_rounding_does_not_push_the_air_along(sign):
    """The collision once set the momentum anew instead of leaving it, and rounding sped the air up by 7e-8 of itself in every step.

    That is nothing for the flow, but summed over a tunnel it hid up to 6 % of the car's drag from the air's side of the balance.
    """
    from sim4stem.cfd.sparse import SparseLattice
    lattice, wave = SparseLattice((4, 4, 4), 1e-3), 2 * np.pi / 32
    lattice.set_state(lambda x: (np.column_stack([sign * 0.1 + 0 * x[:, 0], 0.002 * np.sin(wave * x[:, 0]), 0.002 * np.sin(wave * x[:, 1])]), 0.0))
    before = lattice.stored().sum()
    lattice.run(2000, 2000)
    assert abs(lattice.stored().sum() / before - 1) / 2000 < 1e-9


def noted(lattice, level, index):
    """What a seam reads from these cells: density excess, velocity (3), shear (3), stretch (3) and third cumulants (7)."""
    from sim4stem.cfd.sparse import _buffer, _view, _zeros
    rows, notes = _buffer(np.column_stack([index, lattice._seats(level, index)]).astype(np.uint32)), _zeros(17 * len(index))

    def read(encoder):
        lattice._bind(encoder, level)
        encoder.setBuffer_offset_atIndex_(rows, 0, 18)
        encoder.setBuffer_offset_atIndex_(notes, 0, 19)
        lattice._dispatch(encoder, lattice._pipeline("sparse_read", odd=level.time % 2 == 0), len(index))
    lattice._commands(read)
    return _view(notes).reshape(-1, 17)[:len(index)].astype(float)


@on_gpu
def test_third_cumulants_are_rescaled_at_a_seam():
    """They go with the square of the cell. What a filled cell holds must be those of its cube, times 4 or 1/4, after one collision."""
    from sim4stem.cfd.sparse import CUBE, NONE, Region, SparseLattice, _view
    mask, wave = np.zeros((8, 8, 8), bool), 2 * np.pi / 16
    mask[2:6, 2:6, 2:6] = True
    lattice = SparseLattice((4, 4, 4), 0.004, regions=[Region(np.zeros(3, int), mask)], repay=None)         # repaying would change the sources
    lattice.set_state(lambda x: (np.column_stack([0.02 * np.sin(wave * x[:, 2]), 0.03 * np.sin(wave * x[:, 0]), 0.02 * np.cos(wave * x[:, 1])]), 0.0))
    lattice.run(60, 60)

    def collided(c, tau):                                   # `collide` in kernels.metal, for omega above 1.75
        o = 1 / tau
        total, apart = 8 * (o - 2) * (1 + 2 * o) / (7 * o * o - 14 * o - 8), 8 * (o - 2) * (4 * o - 7) / (56 - 50 * o + 9 * o * o)
        triple = 24 * (o - 2) * (3 * o * o - 7 * o - 2) / (48 + 152 * o - 130 * o * o + 29 * o ** 3)

        def relaxed(value, rate):
            return value * (1 - rate) * 0.01 / (np.abs(value) + 0.01)
        out = [relaxed(c[:, 0], triple)]
        for k in (1, 3, 5):
            s, d = relaxed(c[:, k] + c[:, k + 1], total), relaxed(c[:, k] - c[:, k + 1], apart)
            out += [(s + d) / 2, (s - d) / 2]
        return np.stack(out, axis=1)
    for seam, square, wide in ((lattice.levels[1].refill, 1 / 4, 0.25), (lattice.levels[1].give, 4, 0)):
        listed, count = seam["read"]
        held = noted(lattice, seam["source"], _view(listed, np.uint32).reshape(-1, 2)[:count, 0].astype(int))[:, 10:]
        rows = _view(seam["write"][0], np.uint32).reshape(-1, 27)[:seam["write"][1]]
        assert not rows[:, 24:].any()                       # no cube is shifted: there are no walls
        for place, corner in enumerate(CUBE[:8 if wide else 1]):
            weight = np.prod(0.5 + (2 * CUBE - 1) * (2 * corner - 1) * wide, axis=1)
            on, target = np.flatnonzero(rows[:, 8 + place] != NONE), seam["target"]
            around = target.cells(rows[on, 8 + place].astype(int))[:, None] + DIRECTIONS
            on = on[(target.locate(around.reshape(-1, 3)) >= 0).reshape(len(on), 27).all(axis=1)]                # or what it sent is lost
            want = collided(square * np.einsum("k,nkj->nj", weight, held[rows[on, :8]]), target.params[0])
            got = noted(lattice, target, rows[on, 8 + place].astype(int))[:, 10:]
            assert (got * want).sum() / (want * want).sum() == pytest.approx(1, abs=0.02) and np.abs(want).max() > 1e-5


def tilted(size, middle, climb, turn):
    """A box with these sides, turned about y and then about z."""
    box, (a, b) = slab(-np.array(size) / 2, np.array(size) / 2), (climb, turn)
    about_y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    about_z = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return Mesh(box.vertices @ (about_y @ about_z).T + middle, box.faces)


BODIES = {"none": lambda: None, "ball": lambda: ball(9.0, (23.3, 23.4, 18.2)), "plate": lambda: tilted((22, 18, 0.4), (23.3, 23.4, 18.2), 0.2, 0.1),
          "plate between cells": lambda: tilted((22, 18, 0.4), (23.3, 23.4, 17.75), 0.2, 0.1),              # at the seam, where the other holds centres of cells
          "block on the road": lambda: slab((13.3, 14.2, -3), (34.4, 32.8, 9.3)), "deep block": lambda: slab((14.6, 14.4, -3), (32.4, 32.6, 9.3))}


def closed_box(body, seam, repay=1.0, viscosity=1e-3, gusts=0.03, wind=0.08, excess=0.0, warm=400, steps=800, road=(0, 0, 0)):
    """(what the air lost of its momentum along x, what the body took, what the road took, change of the mass, the lattice): turbulence or an
    even wind in a closed box over a road. `seam` says where the finer grid is: nowhere, round the body, round it but not inside it, or ending in its middle."""
    from sim4stem.cfd.sparse import CELLS, GHOST, Region, SparseLattice, _view
    from sim4stem.cfd.surface import ROAD
    n, made, mask = 48, BODIES[body](), np.zeros((12, 12, 10), bool)
    mask[{"round": slice(1, -1), "hollow": slice(1, -1), "half": slice(1, 6), "corner": slice(1, 6)}.get(seam, slice(0, 0)), 1:-1 if seam != "corner" else 6, :8] = True
    if seam == "hollow":
        mask[4:8, 4:8, :2] = False                          # begins inside the deep block, right behind its walls
    grids = (0, 1) if seam else (0,)
    cuts = {k: surface.cut(surface.Body(made), np.zeros(3), 0.5 ** k, (-1, -1, -1), (n * 2 ** k, n * 2 ** k, 40 * 2 ** k), (True, True, False), road=True)
            for k in grids} if made else None
    lattice = SparseLattice((6, 6, 5), viscosity, ("periodic",) * 4 + ("road", "slip"), cuts=cuts, regions=[Region(np.zeros(3, int), mask)] if seam else [],
                            road=road, repay=repay)
    random = np.random.default_rng(1)
    waves = [(random.normal(size=3), random.integers(-3, 4, 3), random.uniform(0, 2 * np.pi)) for _ in range(40)]

    def air(x):
        u = np.zeros((len(x), 3))
        if gusts:
            u = sum(np.cross(a, k) * np.cos(2 * np.pi * x @ k / n + phase)[:, None] for a, k, phase in waves)
            u *= gusts / u.std()
        return u + np.array([wind, 0, 0]), excess

    def mass():
        total = 0.0
        for level in lattice.levels:
            index = np.flatnonzero(_view(level.flags, np.uint8)[:-CELLS] < GHOST)
            if level.depth:
                index = index[lattice._holds(*lattice._covered(level), level.cells(index) // 2)]
            total += lattice.look(level, index)[1].astype(float).sum() / 8 ** level.depth
        return total / (n * n * 38)
    lattice.set_state(air)
    if warm:
        lattice.run(warm, warm)
    lattice.reset()
    before, held = lattice.stored().sum(), mass()
    force = lattice.run(steps, 50, tally=1)[0][:, 0, 0].mean() * steps
    taken = 0.0
    for level in lattice.levels:
        owned = level.wall_part == ROAD
        whole, beside = _view(level.whole)[:6 * level.near_count].reshape(-1, 6), _view(level.tread)[:2 * level.near_count].reshape(-1, 2)
        taken += (whole[owned, 0].sum(dtype=float) + beside[~owned, 1].sum(dtype=float)) / 8 ** level.depth
    return before - lattice.stored().sum(), force, taken, mass() - held, lattice


@on_gpu
def test_no_mass_or_momentum_is_made_where_turbulence_crosses_a_seam():
    """The seams once pushed the wake behind the Ahmed car: its drag read 5 % high and the air's momentum was off by a fifth of it.

    At the road they still missed 5 % of its friction until the road's force had the same border as the air, and the pressure on
    links that end in it was charged to it.
    """
    for seam in ("half", "corner"):
        lost, _, road, mass, _ = closed_box("none", seam, viscosity=2e-4)
        assert abs(mass) < 1e-6 and lost == pytest.approx(road, rel=3e-3)
    lost, _, road, mass, _ = closed_box("none", "half", viscosity=2e-4, repay=None)
    assert abs(mass) > 1e-5 and abs(lost / road - 1) > 0.02                                 # what the test is there to catch


@on_gpu
@pytest.mark.parametrize("body", ["ball", "plate", "plate between cells", "block on the road"])
def test_a_seam_through_the_walls_of_a_body_loses_nothing(body):
    """Without the accounts at walls 5 to 90 % of what the air lost was in nobody's account here."""
    lost, force, road, _, lattice = closed_box(body, "half", viscosity=2e-4)
    assert lost == pytest.approx(force + road, rel=1e-2) and lattice.levels[1].faces["unpaid"] == 0 and lattice.cramped < 5


@on_gpu
def test_no_air_belongs_to_two_grids_where_the_finer_one_ends_inside_a_body():
    """On the car a sheet of coarse cells was left between a seam and the wall of a wing, beside fine cells that step by themselves. It
    was paid for all that crossed the seam, but nobody asked for its pressure: that ran away, and the flight ended after half a length."""
    from sim4stem.cfd.sparse import CELLS, CUBE, GHOST, _view
    lost, force, road, _, lattice = closed_box("deep block", "hollow", viscosity=2e-4)
    outer, inner = lattice.levels
    cells = outer.cells(np.flatnonzero(_view(outer.flags, np.uint8)[:-CELLS] < GHOST))
    own = np.append(inner.usable_air[:inner.count * CELLS], False)[inner.locate((2 * cells[:, None] + CUBE).reshape(-1, 3))].reshape(-1, 8)
    solid = surface.cut(surface.Body(BODIES["deep block"]()), np.zeros(3), 0.5, (-1, -1, -1), (96, 96, 80), (True, True, False), road=True).solid
    at = 2 * cells[:, None] + CUBE + 1
    inside = solid[at[..., 0] % 96, at[..., 1] % 96, np.minimum(at[..., 2], 79)]
    assert not (own.any(axis=1) & (own | inside).all(axis=1)).any()
    assert lost == pytest.approx(force + road, rel=1e-2)


@on_gpu
@pytest.mark.parametrize("body", ["ball", "plate", "block on the road"])
def test_still_air_under_pressure_stays_still_past_a_seam_through_walls(body):
    _, force, _, _, lattice = closed_box(body, "corner", gusts=0, wind=0, excess=0.01, warm=0, steps=100)
    for level in lattice.levels:
        velocity, excess = lattice.look(level, np.flatnonzero(level.usable_air[:level.count * 512]))
        assert np.abs(velocity).max() < 5e-7 and np.abs(excess - 0.01).max() < 5e-7
    assert abs(force) < 0.01 * 100 * 0.01 / 3 * 18 * 18                                     # of the pressure on one side of it


@on_gpu
def test_a_seam_fills_no_cell_through_a_thin_plate():
    """All eight sources of a filled cell lie on its side of the plate, and a cell at the plate gives its own air, not its neighbour's."""
    from sim4stem.cfd.sparse import NONE, _view
    *_, lattice = closed_box("plate between cells", "half", repay=None, warm=0, steps=100)
    middle = np.array([23.3, 23.4, 17.75])
    axes = np.linalg.svd(BODIES["plate between cells"]().vertices - middle)[2]                            # the longest way, the next, and out of the plate

    def side(level, index):
        place = ((level.cells(index) + 0.5) / 2 ** level.depth - middle) @ axes.T
        over = (np.abs(place[:, 0]) < 8) & (np.abs(place[:, 1]) < 6) & (np.abs(place[:, 2]) < 6)           # not round an edge
        return np.sign(place[:, 2]) * over
    checked = 0
    for seam in (lattice.levels[1].refill, lattice.levels[1].give):
        listed, count = seam["read"]
        sources = side(seam["source"], _view(listed, np.uint32).reshape(-1, 2)[:count, 0].astype(int))
        rows = _view(seam["write"][0], np.uint32).reshape(-1, 27)[:seam["write"][1]]
        for place in range(8):
            on = rows[:, 8 + place] != NONE
            here, there = side(seam["target"], rows[on, 8 + place].astype(int))[:, None], sources[rows[on, :8]]
            assert not (here * there < 0).any()
            checked += int((here != 0).sum())
    assert checked > 500
    for level in lattice.levels:
        index = level.wall_index[level.wall_thin & level.usable_air[level.wall_index]]            # cells that step by themselves
        velocity, excess = lattice.look(level, index)
        assert np.abs(noted(lattice, level, index)[:, :4] - np.column_stack([excess, velocity])).max() < 1e-6 and len(index) > 100


@on_gpu
@pytest.mark.parametrize("plate", ["plate", "plate between cells"])
def test_a_seam_across_a_thin_plate_puts_no_load_on_it(plate):
    """Cells at a thin wall could once not feed a seam, and their neighbours were guessed from further away. Half in fine cells, the
    plate then read 1.3 to 1.4 times the drag that it has all in fine cells, with 7 to 16 times the load at the seam."""
    whole, half = (closed_box(plate, seam, gusts=0, warm=600, steps=200) for seam in ("round", "half"))
    assert half[1] == pytest.approx(whole[1], rel=0.03)


@on_gpu
def test_air_that_moves_with_the_road_stays_even_past_a_seam():
    from sim4stem.cfd.sparse import CELLS, Region, SparseLattice
    mask, wind = np.zeros((8, 8, 4), bool), np.array([0.08, 0.03, 0.0])
    mask[2:6, 2:6, :2] = True
    mask[4:, 4:] = False
    lattice = SparseLattice((4, 4, 3), 1e-3, ("periodic",) * 4 + ("road", "slip"), regions=[Region(np.zeros(3, int), mask)], road=tuple(wind))
    lattice.set_state(lambda x: (np.tile(wind, (len(x), 1)), 0.01))
    lattice.run(200, 200)
    for level in lattice.levels:
        velocity, excess = lattice.look(level, np.flatnonzero(level.usable_air[:level.count * CELLS]))
        assert np.abs(velocity - wind).max() < 2e-4 and np.abs(excess - 0.01).max() < 4e-4


@on_gpu
def test_a_thin_sheet_keeps_the_air_on_its_two_sides_apart(monkeypatch):
    """The cells on either side share one link. One of them used to read what the other had just written, and was dragged along."""
    from sim4stem.cfd.sparse import GHOST, SparseLattice, _view
    monkeypatch.setattr(surface, "_shut_in", lambda found, periodic: np.ones(len(found.cells), bool))     # both sides stay air
    sheets = joined(*[Mesh(np.array([[-9, -9, z], [30, -9, z], [30, 30, z], [-9, 30, z]], float), np.array([(0, 1, 2), (0, 2, 3)])) for z in (4.3, 12.4)])
    found = surface.cut(surface.Body(Mesh(sheets.vertices, sheets.faces)), np.zeros(3), 1.0, (-1, -1, -1), (16, 16, 16), (True,) * 3)
    lattice = SparseLattice((2, 2, 2), 0.01, cuts={0: found})
    level = lattice.levels[0]
    index = np.flatnonzero(_view(level.flags, np.uint8) < GHOST)
    height = level.cells(index)[:, 2] + 0.5
    moving = (height > 4.3) & (height < 12.4)
    lattice.set_state(lambda x: (np.where(((x[:, 2] > 4.3) & (x[:, 2] < 12.4))[:, None], (0.05, 0.02, 0.0), 0.0), 0.0))
    lattice.run(100, 100)
    velocity = lattice.look(level, index)[0]
    assert np.abs(velocity[~moving]).max() < 1e-6 and velocity[moving, 0].max() > 0.02


def channel(offset, height=15.0):
    """(force on the walls, its pressure along the wall, mean and least of the friction map), each over the exact friction."""
    from sim4stem.cfd.sparse import SparseLattice, _view
    speed, n = 0.05, 24
    viscosity = speed * height / 20
    body = slab((-9, -9, offset), (17, 17, offset + n - height))
    found = surface.cut(surface.Body(body), np.zeros(3), 1.0, (-1, -1, -1), (8, 8, n), (True,) * 3)
    lattice = SparseLattice((1, 1, 3), viscosity, cuts={0: found}, force=(8 * viscosity * speed / height ** 2, 0, 0))
    lattice.run(int(1.5 * height ** 2 / viscosity), 500)
    force = lattice.run(200, 100, tally=1)[0][-1, 0]
    level, exact = lattice.levels[0], 4 * viscosity * speed / height
    shear = _view(level.skin_sum).reshape(-1, 6)[:level.near_count, 2] / lattice.tallies / exact
    return force[0] / (exact * 128), force[3] / (exact * 128), shear.mean(), shear.min()


@on_gpu
@pytest.mark.parametrize("offset", [1.0, 1.3, 1.5])
def test_friction_in_a_channel_with_walls_anywhere_in_a_cell(offset):
    force, press, mean, least = channel(offset)
    assert force == pytest.approx(1, abs=0.01) and press == pytest.approx(0, abs=1e-3)
    assert 0.94 < mean < 1.03 and least > 0.89


@on_gpu
def test_what_the_air_loses_is_found_on_the_body_and_the_road():
    """A cell that touches a body and the road gives to both. Its share of the road was once in neither account: 1.3 % of the car's drag."""
    from sim4stem.cfd.sparse import SparseLattice, _view
    from sim4stem.cfd.surface import ROAD
    block = surface.Body(slab((10.3, 10.3, -3.0), (18.2, 18.2, 5.4)))       # stands in the road
    found = surface.cut(block, np.zeros(3), 1.0, (-1, -1, -1), (32, 32, 32), (True, True, False), road=True)
    lattice = SparseLattice((4, 4, 4), 5e-3, ("periodic",) * 4 + ("road", "slip"), cuts={0: found}, road=(0, 0, 0))
    lattice.set_state(lambda x: (np.tile([0.08, 0.0, 0.0], (len(x), 1)), 0.0))
    lattice.run(400, 400)
    lattice.reset()
    before, steps, level = lattice.stored().sum(), 1000, lattice.levels[0]
    body = lattice.run(steps, 100, tally=1)[0][:, 0, 0].mean() * steps
    owned = level.wall_part == ROAD
    road = _view(level.whole).reshape(-1, 6)[owned, 0].sum(dtype=float)
    beside = _view(level.tread).reshape(-1, 2)[~owned, 1].sum(dtype=float)
    lost = before - lattice.stored().sum()
    assert lost == pytest.approx(body + road + beside, rel=3e-3)
    assert abs(beside) > 0.01 * lost                          # large enough for the test to notice that it is missing


@on_gpu
def test_sphere_drag_and_a_run_that_is_resumed(tmp_path):
    from sim4stem.cfd.sparse import SparseTunnel

    def tunnel():
        return SparseTunnel(surface.Body(ball(0.5)), 1 / 24, 4, speed=1.0, density=1.0, viscosity=0.01, road=False, shell=8, margins=(5, 8, 4, 4), calm=(0.3, 0.3))
    one, two = tunnel(), tunnel()           # with the strip that swallows sound, whose memory a checkpoint must hold too
    one.run(14.0)
    one.run(1.0, tally=True)
    one.save(tmp_path)
    one.run(1.0, tally=True)
    two.restore(tmp_path)
    two.run(1.0, tally=True)
    (tmp_path / "tread-0.npy").unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        two.restore(tmp_path)
    assert np.array_equal(one.samples, two.samples) and np.array_equal(one._stored, two._stored)
    reading = one.reading(2.0)
    assert reading.drag_area / (np.pi / 4) == pytest.approx(1.10, abs=0.03)             # published 1.084-1.10; 24 cells
    assert np.nanmax(one.field((-1.5, -0.6, -0.6), (1.5, 0.6, 0.6), 0.05).rms) < 2e-3              # the flow is steady, so nothing may seem to swing
    skin, mesh = one.skin(), ball(0.5)
    whole, rub = (values[0, 0] for values in skin.by_part(1))
    assert whole == pytest.approx(reading.area[0, 0], rel=1e-3) and skin.area.sum() == pytest.approx(np.pi, rel=0.01)
    assert rub == pytest.approx(reading.area[0, 0] - reading.pressure_area[0, 0], rel=0.12)       # on a wall without thin edges the links agree
    found = skin.onto(mesh.vertices, surface.corner_normals(mesh.vertices, mesh.faces))
    pressure, friction = surface.summed(mesh.vertices, mesh.faces, found["cp"], found["friction"])
    assert pressure[:, 0].sum() == pytest.approx(reading.pressure_area[0, 0], rel=0.03)
    assert friction[:, 0].sum() == pytest.approx(rub, rel=0.05)         # the map is a mean over neighbours on a ball of 12 cells


@on_gpu
def test_the_momentum_of_the_air_gives_the_drag_too():
    """In a flow that is still starting, so that what the air stores counts, and across three grids."""
    from sim4stem.cfd.sparse import SparseTunnel
    from sim4stem.cfd.sparse_checks import balance, balanced
    tunnel = SparseTunnel(surface.Body(ball(0.5)), 1 / 16, 3, speed=1.0, density=1.0, viscosity=0.005, road=False, shell=8, margins=(4, 6, 3, 3), half_storage=False)
    tunnel.run(5.0)
    tunnel.run(3.0, tally=True)
    air, links, _, gained, _ = balance(tunnel, tunnel.reading(3.0), -3.5, 5.0)
    assert air == pytest.approx(links, rel=0.02) and "WARNING" not in balanced(tunnel, tunnel.reading(3.0), 1.0)
    assert abs(gained) > 0.01 * links


@on_gpu
def test_sound_leaves_the_tunnel_and_the_wind_stays():
    """Trapped sound shook the layer on a round nose and closed its bubble a third too early, and moved the Ahmed car's drag by a tenth."""
    from sim4stem.cfd.sparse import CELLS, SparseLattice

    def after(**settings):
        lattice = SparseLattice((12, 1, 6), 1e-4, ("inlet", "outlet", "periodic", "periodic", "slip", "slip"), inlet=(0.1, 0, 0), sponge=12, sponge_viscosity=0.02, **settings)
        along, across = np.pi / 60, np.pi / 46
        lattice.set_state(lambda x: (np.tile([0.1, 0.0, 0.0], (len(x), 1)), 0.0015 * np.cos(along * x[:, 0]) * (1 + np.cos(across * x[:, 2]))))
        lattice.run(1500, 500)
        level = lattice.levels[0]
        velocity, excess = lattice.look(level, np.flatnonzero(level.usable_air[:level.count * CELLS]))
        return excess.std(), velocity[:, 0].mean()
    hard, soft, strip = after(), after(soft=True), after(calm=(12, 0, 0, 0, 10, 10))
    assert soft[0] < 0.3 * hard[0] and strip[0] < 0.1 * hard[0]
    assert soft[1] == pytest.approx(0.1, rel=2e-4) and strip[1] == pytest.approx(0.1, rel=2e-4)


@pytest.mark.slow
@on_gpu
def test_gusts_arrive_with_the_strength_asked_for():
    from sim4stem.cfd.sparse import Box, Gusts, SparseTunnel
    sheet = Mesh(np.array([[0, -9, 0], [0.05, -9, 0], [0.05, 9, 0], [0, 9, 0]], float), np.array([(0, 1, 2), (0, 2, 3)]))
    body = surface.Body(sheet)
    body.__dict__["frontal_area"] = 0.0                     # a sheet along the wind
    tunnel = SparseTunnel(body, 1 / 16, 2, speed=1.0, density=1.0, viscosity=1e-4, road=False, span=2.0, length=1.0, shell=8, margins=(8, 4, 0, 4), calm=(0.2, 0.2),
                          boxes=(Box(1 / 16, (-6.4, -9, -1.8), (-1, 9, 1.8)),), gusts=Gusts(0.02, 0.6, (-6.0, -9, -1.5), (-4.5, 9, 1.5)), half_storage=False)
    tunnel.run(6.0)
    tunnel.run(20.0, tally=True)
    found = np.sqrt(np.nanmean(tunnel.field((-4.0, 0, -1), (-3.0, 2, 1), 0.1).stresses[..., :3], axis=(0, 1, 2)))
    assert found == pytest.approx(0.02, rel=0.2)


@pytest.mark.slow
@on_gpu
def test_a_seam_may_cut_through_a_wall():
    """The front half of a sphere with cells half as large as the rest: no force may be lost or counted twice."""
    from sim4stem.cfd.sparse import SparseTunnel

    def drag(cells, levels, focus=None):
        tunnel = SparseTunnel(surface.Body(ball(0.5)), 1 / cells, levels, speed=1.0, density=1.0, viscosity=0.01, road=False, shell=8, margins=(5, 8, 4, 4),
                              calm=(0.3, 0.3), half_storage=False, focus=focus)
        tunnel.run(14.0)
        tunnel.run(1.0, tally=True)
        return tunnel.reading(1.0).drag_area / (np.pi / 4), tunnel.skin().area.sum() / np.pi
    fine, half = drag(32, 5), drag(32, 5, lambda places, parts, normals: places[:, 0] < 0)
    assert half[0] == pytest.approx(fine[0], rel=0.02)
    assert half[1] == pytest.approx(1, abs=0.02)            # 1.04 when the strip that both grids hold was counted twice


def rolling(cell, radius=14.25e-3, width=15e-3, speed=20.0):
    """A plain wheel that rolls on the road, with its contact patch as part 1."""
    from sim4stem.cfd.sparse_checks import cylinder
    made = cylinder((0.0, 0.0), radius, -width / 2, width / 2, sides=180)
    mesh = Mesh(made.vertices[:, [0, 2, 1]] + [0, 0, radius], made.faces)
    parts = (surface.Part("wheel", (0.0, -speed / radius, 0.0), (0.0, 0.0, radius)), surface.Part("patch"))
    return surface.Body(mesh if mesh.signed_volume > 0 else mesh.flipped(), parts, (surface.Contact(0.0, radius, -width / 2, width / 2, 1),))


def test_the_wedge_under_a_wheel_is_two_cells_high_and_belongs_to_the_patch():
    cell, radius = 0.5e-3, 14.25e-3
    found = surface.cut(rolling(cell), np.array([-0.02, -0.01, 0.0]), cell, (0, 0, -1), (80, 40, 61), road=True)
    x = np.flatnonzero(found.solid[:, 20, 1]) * cell - 0.02 + cell / 2
    assert x.max() == pytest.approx(np.sqrt(2 * radius * 2 * cell), abs=1.5 * cell)
    assert (found.owner == 1).sum() > 20 and set(np.unique(found.owner)) == {0, 1}


def test_a_wheel_of_the_car_moves_with_the_road_where_it_touches_it():
    from types import SimpleNamespace as Some
    body = rolling(1e-3)
    wheel = Some(name="wheel", mesh=Mesh(body.mesh.vertices, body.mesh.faces))
    geometry = Some(bodies=[wheel], chamber=None, wheels=[Some(centre=np.array([0.0, 0.0, 14.25e-3]), radius=14.25e-3, bodies=[wheel])])
    part = surface.car_body(geometry, 20.0).parts[0]
    assert np.cross(part.rotation, np.array([0.0, 0.0, 0.0]) - part.centre) == pytest.approx([20.0, 0.0, 0.0])


def test_a_cover_that_touches_the_axle_stands_still():
    """In the car's CAD file the outer discs sit on the axles, half a millimetre from the wheels. They once were spun with them."""
    from types import SimpleNamespace as Some
    from sim4stem.cfd.sparse_checks import cylinder

    def disc(name, radius, low, high):                      # round the y axis
        made = cylinder((0.0, 0.0), radius, low, high, sides=60)
        return Some(name=name, mesh=Mesh(made.vertices[:, [0, 2, 1]] + [0, 0, 14.25e-3], made.faces))
    axle, wheel, hub = disc("axle", 2e-3, -20e-3, 8e-3), disc("wheel", 14.25e-3, -5e-3, 5e-3), disc("hub", 5e-3, 5.02e-3, 6e-3)
    for gap, turns in ((0.01e-3, False), (0.5e-3, True)):
        cover = disc("cover", 13e-3, 8e-3 + gap, 9e-3)
        cover.mesh = Mesh(np.concatenate([cover.mesh.vertices, [[0, 8e-3 + gap, 14.25e-3]]]), cover.mesh.faces)              # a corner on the axle's end
        axle.mesh = Mesh(np.concatenate([axle.mesh.vertices, [[0, 8e-3, 14.25e-3]]]), axle.mesh.faces)
        rolling_one = Some(centre=np.array([0.0, 0.0, 14.25e-3]), radius=14.25e-3, bodies=[cover, wheel, hub])
        body = surface.car_body(Some(bodies=[axle, cover, wheel, hub], chamber=None, wheels=[rolling_one]), 20.0)
        spin = {part.name: part.rotation[1] for part in body.parts}
        assert spin["wheel"] == spin["hub"] == pytest.approx(-20 / 14.25e-3) and spin["axle"] == 0 and (spin["cover"] != 0) == turns


def test_axle_loads_of_a_lift_between_the_axles():
    from types import SimpleNamespace as Some
    from sim4stem.cfd.sparse import axle_loads
    lifted = Some(area=np.array([[0.0, 0.0, 1.0]]), volume=np.array([[0.0, -0.1, 0.0]]))            # 1 upwards, a quarter of the way back
    assert axle_loads(lifted, 0.0, 0.4) == pytest.approx((-0.75, -0.25))


@on_gpu
def test_a_ball_that_spins_in_still_air_drags_it_round_and_goes_nowhere():
    from sim4stem.cfd.sparse import SparseLattice, _view
    centre, spin = np.array([15.2, 15.2, 15.2]), np.array([0.0, -0.01, 0.0])
    found = surface.cut(surface.Body(ball(6.3, centre)), np.zeros(3), 1.0, (-1, -1, -1), (32, 32, 32), (True,) * 3)
    lattice = SparseLattice((4, 4, 4), 0.05, cuts={0: found}, motions=[((0, 0, 0), spin, centre)])
    lattice.run(300, 300)
    level = lattice.levels[0]
    skin = np.cross(spin, level.cells(level.wall_index) + 0.5 - centre)
    air = _view(level.airs).reshape(-1, 4)[:level.near_count, :3]
    assert 0.5 < (air * skin).sum() / (skin * skin).sum() < 1.1 and np.abs(air.mean(axis=0)).max() < 0.02 * np.abs(skin).max()


@on_gpu
def test_the_air_loses_what_a_rolling_wheel_and_the_road_take():
    """The road's push on the cells beside the wheel once was in nobody's account: 3 % of the wheel's drag here."""
    from sim4stem.cfd.sparse import SparseTunnel
    from sim4stem.cfd.sparse_checks import balance
    tunnel = SparseTunnel(rolling(1.5e-3), 1.5e-3, 1, margins=(2.0, 4.0, 1.2, 1.2), half_storage=False)
    tunnel.run(5.0)
    tunnel.run(5.0, tally=True)
    air, links, *_ = balance(tunnel, tunnel.reading(5.0), -0.0428, 0.0855)
    assert air == pytest.approx(links, rel=0.02)


def test_two_of_three_directions_decide_what_is_solid():
    """A hole in the CAD must not open a body, and two loose sheets must not become one."""
    whole = slab((8.3, 8.3, 8.3), (24.3, 24.3, 24.3))
    flat = np.abs(whole.area_vectors[:, 2]) > 1
    assert cut(Mesh(whole.vertices, whole.faces[1:])).solid.sum() == 16 ** 3
    assert not cut(Mesh(whole.vertices, whole.faces[flat])).solid.any()


@on_gpu
def test_moment_of_the_drag_and_pressure_where_the_air_stops():
    from sim4stem.cfd.sparse import SparseTunnel
    tunnel = SparseTunnel(surface.Body(ball(0.5)), 1 / 16, 3, speed=1.0, density=1.0, viscosity=0.01, road=False, shell=6, margins=(3, 5, 3, 3), about=(0.0, 0.0, -2.0))
    tunnel.run(6.0)
    tunnel.run(1.0, tally=True)
    reading = tunnel.reading(1.0)
    assert reading.volume[0, 1] == pytest.approx(2 * reading.area[0, 0], rel=0.02)
    assert np.nanmax(tunnel.field((-0.7, -0.1, -0.1), (-0.4, 0.1, 0.1), 0.05).pressure) == pytest.approx(1.1, abs=0.15)
