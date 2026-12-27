# © 2026 Ermis Tatsis. All rights reserved.
"""Reading a Blender file: size, parts, chamber and wheels."""

from dataclasses import replace

import known_solids
import numpy as np
import pytest

from sim4stem.geometry import blend, car as cars, own
from sim4stem.geometry.mesh import Mesh, merged

DRAWN = 2.6755              # how many times too large the file of these tests is

try:
    blend.blender()
    HAS_BLENDER = True
except FileNotFoundError:
    HAS_BLENDER = False


@pytest.fixture(scope="module")
def solids():
    """The block on wheels with round sizes, one mesh per part, in m."""
    mesh = known_solids.build(replace(known_solids.Shape(), wheel_diameter=28.5, chamber_diameter=18.5)).mesh
    return [Mesh(p.vertices, p.faces, names=(name,)) for k, name in enumerate(mesh.names) for p in [mesh.part(mesh.labels == k)]]


def pin(diameter, n=64):
    turn = 2 * np.pi * np.arange(n) / n
    ring = 0.5 * diameter * np.column_stack([np.cos(turn), np.sin(turn)])
    points = np.concatenate([np.column_stack([ring, np.full(n, z)]) for z in (0.0, 1.0)])
    faces = [(i, (i + 1) % n, n + (i + 1) % n) for i in range(n)] + [(i, n + (i + 1) % n, n + i) for i in range(n)]
    return Mesh(points, np.array(faces))


def test_round_features_give_their_diameters():
    found = blend.circles(merged([pin(3.0), pin(7.0).placed(offset=(20, 0, 0)), pin(18.5).placed(np.eye(3)[[2, 0, 1]])]))
    assert sorted(found) == pytest.approx([3.0, 7.0, 18.5], rel=1e-9)


def test_scale_is_found_among_odd_sizes():
    """Twenty round sizes among sixty odd ones, drawn at an unround scale."""
    odd = np.random.default_rng(3).uniform(2.5, 60, 60)
    sizes = np.concatenate([np.arange(3, 23) * 0.5 + 2, odd]) * 1e-3 * DRAWN
    scale, share, typical = blend.find_scale(sizes, 0.2609 * DRAWN)
    assert scale == pytest.approx(DRAWN, rel=2e-4)
    assert share > 5 * typical


def test_names_lose_what_cad_programs_add():
    assert [blend.short(n) for n in ("assembly - halo.stp-1-1", "car - body.step-1-1", "wheel")] == ["halo-1", "body-1", "wheel"]


def test_chamber_is_found_beside_a_rounding_on_the_same_cylinder(solids):
    """A piece of the same cylinder far ahead, and fine meshing round the hole, must not move it."""
    car = merged(solids)
    plain = cars.find_chamber(car)
    axis = (plain.closed + plain.opening) / 2
    turn = np.pi / 4 * np.linspace(0, 1, 9)
    ring = 9.25e-3 * np.column_stack([np.zeros(9), np.cos(turn), np.sin(turn)]) + axis
    strip = np.concatenate([ring + (x - axis[0], 0, 0) for x in (0.010, 0.030)])
    faces = np.array([f for i in range(8) for f in ((i, i + 1, i + 10), (i, i + 10, i + 9))])
    found = cars.find_chamber(merged([car, Mesh(strip, faces), Mesh(strip, faces[:, ::-1])]))
    assert found.depth == pytest.approx(plain.depth, abs=1e-6) and found.diameter == pytest.approx(plain.diameter, abs=1e-6)
    assert found.closed == pytest.approx(plain.closed, abs=1e-6)


def test_loose_pieces_of_a_wheel_turn_with_it(solids):
    """A spoke that is not round belongs to the wheel whose name it carries; the same spoke under another name does not."""
    wheel = next(s for s in solids if s.names[0] == "wheel front left")
    middle = np.array(wheel.bounds).mean(axis=0)
    spoke, _ = known_solids.loft([(-4, 1, -1, 1), (4, 1, -1, 1)])
    for name, turning in (("wheel front left", True), ("stand", False)):
        piece = Mesh(spoke.vertices * 1e-3 + middle, spoke.faces, names=(name,))
        found = cars.analyse(merged([*solids, piece]), unit="m")
        assert sum(len(w.bodies) for w in found.wheels) == 4 + turning


def test_own_car_is_found_and_explained(tmp_path, monkeypatch):
    monkeypatch.delenv("SIM4STEM_CAR", raising=False)
    monkeypatch.setattr(own, "FOLDER", tmp_path)
    with pytest.raises(FileNotFoundError, match="holds no car"):
        own.own_file()
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "a.stl").touch()
    assert own.own_file().name == "a.stl"
    (tmp_path / "mine" / "b.blend").touch()
    with pytest.raises(FileNotFoundError, match="holds 2 cars"):
        own.own_file()
    monkeypatch.setenv("SIM4STEM_CAR", str(tmp_path / "gone.stl"))
    with pytest.raises(FileNotFoundError, match="no such file"):
        own.own_file()


WRITE = """
import bpy, sys, numpy as np
source, target = sys.argv[sys.argv.index("--") + 1:]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
held = np.load(source)
for name in {k[:-2] for k in held.files}:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(held[name + "|v"].tolist(), [], held[name + "|f"].tolist())
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("assembly - " + name + ".step-1-1", mesh))
sticker = bpy.data.meshes.new("sticker")
sticker.from_pydata([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], [], [(0, 1, 2, 3)])
bpy.context.scene.collection.objects.link(bpy.data.objects.new("sticker", sticker))
bpy.ops.wm.save_as_mainfile(filepath=target)
"""


@pytest.mark.skipif(not HAS_BLENDER, reason="needs Blender")
def test_a_blender_file_comes_back_at_its_true_size(solids, tmp_path):
    """Written 2.6755 times too large with a flat sticker on it, read back at the size that was meant."""
    parts = {f"{s.names[0]}|{k}": v for s in solids for k, v in (("v", s.vertices * DRAWN), ("f", s.faces))}
    np.savez(tmp_path / "parts.npz", **parts)
    file = tmp_path / "car.blend"
    blend.run_script(WRITE, tmp_path / "parts.npz", file)
    mesh, scale = blend.read_blend(file, scale=DRAWN)
    assert "sticker" not in " ".join(mesh.names) and scale == DRAWN
    read, meant = cars.analyse(mesh, unit="m"), cars.analyse(merged(solids), unit="m")
    assert read.wheelbase == pytest.approx(meant.wheelbase, abs=1e-6)
    assert read.frontal_area == pytest.approx(meant.frontal_area, rel=1e-3)
    assert read.chamber.depth == pytest.approx(meant.chamber.depth, abs=1e-6)
    assert len(mesh.names) == len(solids)


@pytest.mark.skipif(not HAS_BLENDER, reason="needs Blender")
def test_an_error_inside_blender_is_reported():
    with pytest.raises(RuntimeError, match="made to fail"):
        blend.run_script("raise ValueError('made to fail')")
