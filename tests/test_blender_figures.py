# © 2026 Ermis Tatsis. All rights reserved.
"""Pictures of the air as measurements: what is drawn must be where the data says and in the colour of its scale."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from sim4stem.figures.blender import data, film, lines, pictures, skin, studio, volumes
from sim4stem.geometry.mesh import Mesh

try:
    from sim4stem.geometry.blend import blender
    blender()
    BLENDER = True
except FileNotFoundError:
    BLENDER = False


@pytest.fixture(autouse=True)
def free_disk(monkeypatch):
    """The guard against a full disk is tested on its own; elsewhere the state of this machine must not matter."""
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda folder: type("Usage", (), {"free": 1e12}))


def box(velocity, n=24, solid=None, pressure=0.0):
    """Air in a cube of side 1 round the origin."""
    grid = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n - 0.5] * 3, indexing="ij"), axis=-1)
    solid = np.zeros((n,) * 3, bool) if solid is None else solid(grid)
    return data.Box(velocity(grid).astype(np.float32), np.full((n,) * 3, pressure, np.float32), solid, np.full(3, -0.5), 1 / n)


def spinning(rate):
    return lambda r: rate * np.stack([-r[..., 1], r[..., 0], 0 * r[..., 0]], axis=-1)


def test_q_is_the_square_of_the_spin_and_negative_in_strain():
    inside = (slice(4, -4),) * 3
    assert volumes.spin(box(spinning(3.0)), 1.0)[inside] == pytest.approx(9.0, rel=1e-3)
    assert volumes.spin(box(spinning(3.0)), 2.0)[inside] == pytest.approx(36.0, rel=1e-3)
    strain = box(lambda r: 2 * np.stack([r[..., 0], -r[..., 1], 0 * r[..., 0]], axis=-1))
    assert volumes.spin(strain, 1.0)[inside] == pytest.approx(-4.0, rel=1e-3)


def test_q_is_not_read_next_to_a_wall():
    held = box(spinning(3.0), solid=lambda r: np.abs(r).max(axis=-1) < 0.1)
    q = volumes.spin(held, 1.0)
    assert (q[volumes.beside_walls(held.solid, 2)] == 0).all() and (q[4:-4, 4:-4, 4:-4] > 0).any()


def test_a_level_surface_of_a_sphere_is_closed_smooth_and_faces_outwards():
    n, radius = 40, 12.3
    grid = np.stack(np.meshgrid(*[np.arange(n) - 19.7] * 3, indexing="ij"), axis=-1)
    corners, faces = volumes.isosurface((radius - np.linalg.norm(grid, axis=-1)).astype(np.float32), 0.0)
    mesh = Mesh(corners, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]))
    assert mesh.signed_volume == pytest.approx(4 / 3 * np.pi * radius ** 3, rel=0.01)
    assert np.linalg.norm(corners - 19.7, axis=1) == pytest.approx(radius, abs=0.06)
    edges = np.sort(np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_vortices_stand_where_they_are_and_carry_their_own_values():
    held = box(lambda r: 0 * r, n=40)
    r = held.low + held.cell * (np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), axis=-1) + 0.5)
    q = 1 - np.linalg.norm(r - (0.1, 0, 0), axis=-1) / 0.2
    for finer in (False, True):
        corners, _, (value,) = volumes.vortices(q.astype(np.float32), held.low, held.cell, [r[..., 0]], 0.0, finer=finer, smooth=0)
        assert corners.mean(axis=0) == pytest.approx((0.1, 0, 0), abs=1e-3)
        assert np.ptp(corners, axis=0) == pytest.approx(0.4, abs=0.01) and value == pytest.approx(corners[:, 0], abs=1e-6)


def test_points_put_in_between_are_exact_for_a_cubic():
    x, y, z = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in (9, 8, 7)], indexing="ij")
    made = volumes.doubled((x ** 3 - 2 * x * y ** 2 + z).astype(np.float32))
    x, y, z = np.meshgrid(*[np.arange(2 * n - 1) / 2 for n in (9, 8, 7)], indexing="ij")
    assert made.shape == x.shape and made[2:-2, 2:-2, 2:-2] == pytest.approx((x ** 3 - 2 * x * y ** 2 + z)[2:-2, 2:-2, 2:-2], abs=1e-3)


def test_crumbs_are_left_out_and_the_rest_stays():
    grid = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), axis=-1)
    large, small = (r - np.linalg.norm(grid - c, axis=-1) for r, c in ((9.2, 14.0), (2.3, 32.0)))
    corners, faces = volumes.isosurface(np.maximum(large, small), 0.0)
    kept, rest = volumes.whole(corners, faces, 200)
    alone, only = volumes.isosurface(large, 0.0)
    assert len(rest) == len(only) < len(faces) and np.sort(kept, axis=0) == pytest.approx(np.sort(alone, axis=0))


def test_swirl_is_twice_the_turning_rate_and_positive_from_y_to_z():
    held = box(lambda r: np.stack([1 + 0 * r[..., 0], -3 * r[..., 2], 3 * r[..., 1]], axis=-1))
    assert volumes.swirl(held, 1.0) == pytest.approx(6.0, rel=1e-3)


def test_a_streamline_in_a_vortex_is_a_circle():
    seeds = np.array([[0.2, 0, 0], [0, 0.35, 0.1]])
    for (path, speed), radius, height in zip(lines.trace(box(spinning(2.0)), seeds, longest=3.0), (0.2, 0.35), (0, 0.1)):
        assert np.hypot(path[:, 0], path[:, 1]) == pytest.approx(radius, abs=1e-4)
        assert path[:, 2] == pytest.approx(height) and speed == pytest.approx(2 * radius, rel=1e-3)
        turn = np.unwrap(np.arctan2(path[:, 1], path[:, 0]))
        assert (np.diff(turn) > 0).all() and np.ptp(turn) == pytest.approx(6.0 / radius, rel=0.01)


def test_a_streamline_ends_at_a_wall_and_at_the_edge_of_the_box():
    held = box(lambda r: np.stack([1 + 0 * r[..., 0], 0 * r[..., 0], 0 * r[..., 0]], axis=-1), solid=lambda r: r[..., 0] > 0.2)
    path, _ = lines.trace(held, [[0.0, 0.0, 0.0]], longest=3.0)[0]
    assert path[0, 0] == pytest.approx(-0.5, abs=0.03) and path[-1, 0] == pytest.approx(0.2, abs=0.03)


def test_lines_on_top_of_each_other_are_drawn_once():
    path = np.linspace((0, 0, 0), (1, 0, 0), 200)
    given = [(path, path[:, 0]), (path + (0, 0.004, 0), path[:, 0]), (path + (0, 0.05, 0), path[:, 0]), (path[:4], path[:4, 0])]
    assert [k[0][0, 1] for k in lines.apart(given, 0.01, shortest=0.1)] == [0.0, 0.05]


def test_streaks_run_along_the_flow():
    heading = np.zeros((120, 160, 2))
    heading[..., 0] = 1.0
    covered = np.ones(heading.shape[:2], bool)
    covered[:, 80:84] = False
    made = lines.streaks(heading, covered, length=15)
    assert (made[~covered] == 0).all() and made[covered].std() == pytest.approx(1, abs=0.01)
    along, across = (np.mean(made[10:-10, 10:70] * np.roll(made, 6, axis)[10:-10, 10:70]) for axis in (1, 0))
    assert along > 0.6 and abs(across) < 0.2


def test_a_film_file_gives_back_what_was_put_in():
    loss = np.linspace(0, data.MOST_LOSS, 300)
    assert data.unpack(**data.pack(loss)) == pytest.approx(loss, abs=data.MOST_LOSS / 125)


def sphere(n=24):
    """A closed ball of radius 1 from a level surface."""
    grid = np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2] * 3, indexing="ij"), axis=-1)
    corners, faces = volumes.isosurface(0.4 * n - np.linalg.norm(grid, axis=-1), 0.0)
    return (corners - (n - 1) / 2) / (0.4 * n), np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])


def test_colours_come_from_the_scale_that_is_printed():
    low, middle, high = studio.shade([-5, 0, 5], studio.POLES, -1, 1)
    assert low[2] > 2 * low[0] and high[0] > 2 * high[2] and np.ptp(middle) < 0.06
    assert studio.shade([np.nan], studio.SPEED, 0, 1) == pytest.approx(studio.VOID)
    light = studio.shade(np.linspace(0, 1, 20), studio.SPEED, 0, 1) @ (0.2126, 0.7152, 0.0722)
    assert (np.diff(light) > 0).all()


def test_the_film_starts_and_ends_at_rest():
    eyes = np.array([film.view(s)["eye"] for s in np.linspace(0, 1, 241)])
    speed = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    assert speed[0] < 0.05 * speed.max() and speed[-1] < 0.05 * speed.max() and np.abs(np.diff(speed)).max() < 0.05 * speed.max()
    assert eyes[0] == pytest.approx(film.WAY[0][0]) and eyes[-1] == pytest.approx(film.WAY[1][0])


def slab(long, wide, thick):
    """A closed box of twelve triangles with one corner at the origin."""
    corners = np.array([(x, y, z) for x in (0, long) for y in (0, wide) for z in (0, thick)], float)
    quads = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    return Mesh(corners, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))


def test_halving_long_edges_keeps_the_solid_closed_and_its_volume():
    box = slab(0.1, 0.02, 0.001)
    corners, faces = skin.halved(box.vertices, box.faces, 0.004)
    edges = np.sort(np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1)
    assert np.linalg.norm(corners[edges[:, 0]] - corners[edges[:, 1]], axis=1).max() <= 0.004
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all() and len(faces) > 100
    assert Mesh(corners, faces).signed_volume == pytest.approx(box.signed_volume) == pytest.approx(2e-6)


def test_the_sharp_edges_of_a_slab_are_its_twelve():
    assert len(skin.sharp_edges(slab(0.1, 0.02, 0.001))[0]) == 12
    assert len(skin.along_edges(slab(0.1, 0.02, 0.001), 0.001)) == pytest.approx(484, abs=8)


@pytest.mark.slow
@pytest.mark.skipif(not BLENDER, reason="needs Blender")
def test_an_even_skin_keeps_the_edges_of_a_box():
    mesh = skin.even(slab(0.02, 0.01, 0.004), 0.5e-3)
    assert mesh.bounds[1] == pytest.approx((0.02, 0.01, 0.004), abs=1e-6)
    assert skin.area(mesh.vertices, mesh.faces) == pytest.approx(6.4e-4, rel=0.01)


@pytest.mark.slow
@pytest.mark.skipif(not BLENDER, reason="needs Blender")
def test_an_even_skin_lies_on_the_part_and_keeps_its_name():
    vertices, faces = sphere(40)
    mesh = skin.even(Mesh(0.01 * vertices, faces, None, ("ball",)), 0.5e-3)
    edges = np.linalg.norm(mesh.vertices[mesh.faces[:, 0]] - mesh.vertices[mesh.faces[:, 1]], axis=1)
    assert mesh.names == ("ball",) and edges.max() < 1.2e-3
    assert np.linalg.norm(mesh.vertices, axis=1) == pytest.approx(0.01, rel=0.02) and mesh.signed_volume > 0


@pytest.mark.slow
@pytest.mark.skipif(not BLENDER, reason="needs Blender")
def test_what_blender_draws_is_where_the_data_says_and_in_its_colour(tmp_path):
    """Metres, camera and palette, end to end: a red ball, a white thread, a blue cloud and a value on the car."""
    size, camera = (320, 180), {"eye": (-0.2, -0.3, 0.2), "target": (0.05, 0.0, 0.02), "lens": 50.0}
    vertices, faces = sphere()
    places = np.array([[0.0, 0.02, 0.05], [0.12, 0.0, 0.03], [0.05, -0.05, 0.02]])
    car = tmp_path / "car.npz"
    np.savez(car, vertices=0.008 * vertices + (0.02, 0.0, 0.10), faces=faces, part=np.zeros(len(faces), int), colour=np.ones((len(vertices), 3)),
             value=np.tile([0.25, -3.0, 7.0, 1.0], (len(vertices), 1)).astype(np.float32))
    stand = studio.Set(tmp_path, {"mesh": str(car), "paints": ["data"]}, size=size, samples=8, device="CPU", floor=False)
    red = studio.shade(np.ones(len(vertices)), studio.POLES, -1, 1)
    stand.job["things"].append(stand.surface("solid", 0.008 * vertices + places[0], faces, red))
    thread = np.linspace(places[1] - (0, 0, 0.008), places[1] + (0, 0, 0.008), 9)
    stand.job["things"].append(stand.tubes([(thread, np.ones(9))], lambda v: studio.shade(v, studio.SPEED, 0, 1), radius=0.003, taper=1e-4))
    stand.job["things"].append(stand.cloud(np.ones((8, 8, 8)), places[2] - 0.008, 0.002, studio.SPEED, thick=20.0))
    stand.job["frames"].append({"out": str(tmp_path / "a.png"), "camera": camera, "values": str(tmp_path / "a.npy")})
    stand.draw()
    picture = studio.load(tmp_path / "a.png")
    right, down, _ = pictures.project(places, camera, size)
    ball, thread, cloud = (picture[int(round(y)), int(round(x))] for x, y in zip(right, down))
    assert ball[0] > 2 * ball[2] and thread.min() > 0.7 and cloud[2] > 0.7 and cloud[2] > cloud[0] + 0.1       # its rim is thin air
    shown = np.argwhere(picture[..., 0] > 2 * picture[..., 2] + 0.05)
    assert shown.mean(axis=0) == pytest.approx((down[0] - 0.5, right[0] - 0.5), abs=1.0)
    value = np.load(tmp_path / "a.npy")
    x, y, depth = pictures.project([[0.02, 0.0, 0.10]], camera, size)
    assert value[int(y[0]), int(x[0])] == pytest.approx((0.25, -3.0, 7.0, 1.0), abs=1e-4)
    held = np.argwhere(value[..., 3] > 0.5)
    assert held.mean(axis=0) == pytest.approx((y[0] - 0.5, x[0] - 0.5), abs=0.7)
    assert np.sqrt(len(held) / np.pi) == pytest.approx(0.008 / depth[0] * size[0] * 50 / 36, rel=0.05)


def test_a_cloud_keeps_only_its_filled_box_and_its_place(tmp_path):
    density = np.zeros((30, 20, 10))
    density[12:15, 5:9, 0:4] = 0.5
    thing = studio.Set(tmp_path).cloud(density, (1.0, 2.0, 3.0), 0.1, studio.SPEED, 1.0)
    with np.load(thing["file"]) as held:
        assert held["density"].shape == (5, 6, 5) and held["density"].sum() == pytest.approx(density.sum())
        first = held["low"] + held["cell"] * np.argwhere(held["density"] > 0)[0]
    assert first == pytest.approx((1 + 1.2, 2 + 0.5, 3.0))


def test_nothing_is_drawn_on_a_full_disk(tmp_path, monkeypatch):
    stand = studio.Set(tmp_path)
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda folder: type("Usage", (), {"free": 1e9}))
    with pytest.raises(OSError, match="1.0 GB free"):
        stand.surface("solid", np.zeros((3, 3)), np.array([[0, 1, 2]]), np.zeros((3, 3)))
    with pytest.raises(OSError):
        stand.draw()


def test_the_line_of_facts_comes_from_the_file(tmp_path):
    np.savez(tmp_path / "flow_a.npz", low=np.zeros(3), cell=1e-3, speed=17.0, solver_cell=0.25e-3)
    np.savez(tmp_path / "flow_b.npz", low=np.zeros(3), cell=0.5e-3)
    facts = [pictures.Case(tmp_path, tag, tmp_path, tmp_path).facts("Air") for tag in "ab"]
    assert "17 m/s" in facts[0] and facts[0].endswith("0.25 mm") and "20 m/s" in facts[1] and facts[1].endswith("0.5 mm")


def test_a_film_without_instants_says_so(tmp_path):
    np.savez(tmp_path / "flow_a.npz", solid=np.zeros((2, 2, 2), bool))
    with pytest.raises(FileNotFoundError, match="film_a"):
        film.film(pictures.Case(tmp_path, "a", tmp_path, tmp_path), tmp_path)


def test_a_line_reads_the_finer_box_where_there_is_one():
    along = lambda speed: lambda r: np.stack([speed + 0 * r[..., 0], 0 * r[..., 0], 0 * r[..., 0]], axis=-1)
    outer, inner = box(along(1.0)), box(along(0.5))
    inner.low, inner.cell = np.full(3, -0.25), inner.cell / 2
    path, speed = lines.trace(outer, [[0.0, 0.0, 0.0]], longest=2.0, inner=inner)[0]
    assert speed[np.abs(path[:, 0]) < 0.15] == pytest.approx(0.5) and speed[np.abs(path[:, 0]) > 0.26] == pytest.approx(1.0)


def test_smoothing_keeps_an_even_field_and_leaves_what_is_unknown():
    vertices, faces = sphere()
    values = np.tile([1.0, -2.0, 0.5], (len(vertices), 1))
    values[7] = np.nan
    made = skin.smoothed(values, faces, 5)
    assert np.isnan(made[7]).all() and np.delete(made, 7, axis=0) == pytest.approx(np.delete(values, 7, axis=0), abs=1e-5)
    noise = np.random.default_rng(0).standard_normal((len(vertices), 1))
    assert skin.smoothed(noise, faces, 10).std() < 0.3


def test_leaving_out_empty_air_moves_nothing():
    held = box(lambda r: 0 * r, n=40)
    r = held.low + held.cell * (np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), axis=-1) + 0.5)
    q = (1 - np.linalg.norm(r - (0.1, 0, 0), axis=-1) / 0.15).astype(np.float32)
    cut, low, cell, colours = volumes.filled(q, held, 0.0)
    corners, _, _ = volumes.vortices(cut, low, cell, colours, 0.0, smooth=0)
    whole, _, _ = volumes.vortices(q, held.low, held.cell, [], 0.0, smooth=0)
    assert cut.size < 0.25 * q.size and corners == pytest.approx(whole)


def test_a_line_that_goes_round_and_round_is_cut_there():
    turn = np.linspace(0, 12 * np.pi, 1200)
    way = np.linspace(0, 0.2, 400)
    straight = np.stack([way - 0.2, 0 * way, 0 * way], axis=1)
    ball = np.stack([0.004 * np.sin(turn), 0.004 * (1 - np.cos(turn)), 0 * turn], axis=1)
    found = lines.unwound([(np.concatenate([straight, ball[1:]]), np.ones(1599)), (straight, np.ones(400)), (ball, np.ones(1200))])
    assert len(found) == 2 and np.ptp(found[0][0][:, 0]) > 0.17 and np.ptp(found[0][0][:, 1]) < 1e-3 and len(found[1][0]) == 400


def test_the_drag_along_the_car_leaves_out_the_patches_and_says_how_much(tmp_path):
    x = np.linspace(-0.05, 0.2, 6)
    drag = np.zeros((6, 3, 2))
    drag[..., 0, 0], drag[..., 1, 1], drag[..., 2, 0] = np.linspace(0, 10e-4, 6)[:, None].T, np.linspace(0, 1e-4, 6), np.linspace(0, 0.8e-4, 6)
    np.savez(tmp_path / "along_a.npz", x=x, drag=drag, names=np.array(["body", "wing", "contact"]), lengths=2.0)
    held = data.along(tmp_path, "a")
    assert held.drag[-1] == pytest.approx([10e-4, 1e-4]) and held.contact == pytest.approx(0.8e-4) and held.lengths == 2
    np.savez(tmp_path / "along_b.npz", x=x, drag=drag, names=np.array(["contact", "body", "wing"]))
    with pytest.raises(ValueError, match="contact patches"):
        data.along(tmp_path, "b")


def test_a_frame_cut_off_in_the_middle_counts_as_missing(tmp_path):
    from PIL import Image
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8)).save(tmp_path / "a.jpg")
    whole = (tmp_path / "a.jpg").read_bytes()
    (tmp_path / "b.jpg").write_bytes(whole[:len(whole) // 2])
    assert film.drawn(tmp_path / "a.jpg") and not film.drawn(tmp_path / "b.jpg") and not film.drawn(tmp_path / "c.jpg")


def test_the_wedge_under_a_wheel_carries_no_pressure(tmp_path):
    vertices, faces = sphere()
    ball = 0.014 * vertices + (0, 0, 0.014)
    both = np.concatenate([ball, ball + (0.1, 0, 0)]).astype(np.float32)
    np.savez(tmp_path / "surface_a.npz", vertices=both, faces=np.concatenate([faces, faces + len(ball)]), part=np.repeat([0, 1], len(faces)),
             names=np.array(["round", "other"]), cp=np.full(len(both), 0.3), friction=np.zeros((len(both), 3)))
    (tmp_path / "parts.json").write_text('{"round": {"group": "Front wheels"}}')
    cp = pictures.even_pressure(pictures.Case(tmp_path, "a", tmp_path, tmp_path))
    low = both[:, 2] < pictures.SHUT
    assert np.isnan(cp[:len(ball)]).tolist() == low[:len(ball)].tolist() and low.any() and cp[len(ball):] == pytest.approx(0.3)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_film_its_poster_and_its_preview_are_put_together(tmp_path):
    from PIL import Image
    frames = [tmp_path / f"{k}.jpg" for k in range(26)]
    for k, frame in enumerate(frames):
        Image.fromarray(np.full((180, 320, 3), 40 + k, np.uint8)).save(frame)
    (tmp_path / "film_a").mkdir()
    np.savez(tmp_path / "film_a" / "0000.npz", apart=1 / (24 * 500), low=np.array([-0.1, 0, 0]), cell=1e-3, loss=np.zeros((400, 2, 2), np.uint8))
    np.savez(tmp_path / "flow_a.npz", cell=1e-3, speed=20.0)
    vertices, faces = sphere()
    np.savez(tmp_path / "surface_a.npz", vertices=0.1 * vertices, faces=faces, part=0 * faces[:, 0], names=np.array(["ball"]), cp=0 * vertices[:, 0], friction=0 * vertices)
    assert film.behind(pictures.Case(tmp_path, "a", tmp_path, tmp_path)) == pytest.approx(0.2, abs=2e-3)
    film.write(pictures.Case(tmp_path, "a", tmp_path, tmp_path), frames, tmp_path, (320, 180))
    assert film.slowness(pictures.Case(tmp_path, "a", tmp_path, tmp_path)) == pytest.approx(500)
    with Image.open(tmp_path / "car-film.gif") as short, Image.open(tmp_path / "car-film.jpg") as poster:
        assert 12 <= short.n_frames <= 14 and short.info["loop"] == 0 and poster.size == (320, 180)
    assert (tmp_path / "car-film.mp4").read_bytes()[4:8] == b"ftyp"
