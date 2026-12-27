"""Mesh analysis: files, health, exact moments, voxels, the car report and its way into the engine.

Independent references: closed-form volumes and moments, trimesh, and statics written out by hand.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim4stem.dynamics.trajectory import GRAVITY, Car, race
from sim4stem.geometry import car as cars
from sim4stem.geometry import design, measure, report, rules, voxel
import known_solids
from sim4stem.geometry.mesh import Mesh, inside, merged, read, split, weld, write_stl
from sim4stem.models import paper

trimesh = pytest.importorskip("trimesh")

DENSITY = {"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0}      # g/cm3, assumed


def cube(low=(0, 0, 0), high=(1, 1, 1)):
    (x0, y0, z0), (x1, y1, z1) = low, high
    mesh, _ = known_solids.loft([(x0, (y1 - y0) / 2, z0, z1), (x1, (y1 - y0) / 2, z0, z1)])
    return mesh.placed(offset=(0, (y0 + y1) / 2, 0))


def ball(radius=1.0, level=4):
    shape = trimesh.creation.icosphere(subdivisions=level, radius=radius)
    return Mesh(np.array(shape.vertices), np.array(shape.faces))


@pytest.fixture(scope="module")
def model():
    return known_solids.build()


@pytest.fixture(scope="module")
def analysed(model):
    return cars.analyse(model.mesh, unit="m", density=DENSITY)


# --- files, units and health --------------------------------------------------------------

def ascii_stl(mesh, scale):
    lines = []
    for k, name in enumerate(mesh.names):
        lines.append(f"solid {name}")
        for t in mesh.triangles[mesh.labels == k] * scale:
            lines += ["facet normal 0 0 0", "outer loop", *("vertex {!r} {!r} {!r}".format(*map(float, p)) for p in t), "endloop", "endfacet"]
        lines.append(f"endsolid {name}")
    return "\n".join(lines)


def obj(mesh, scale):
    lines = ["v {!r} {!r} {!r}".format(*map(float, p)) for p in mesh.vertices * scale]
    for k, name in enumerate(mesh.names):
        lines += [f"o {name}", *("f {0}//1 {1}//1 {2}//1".format(*(f + 1)) for f in mesh.faces[mesh.labels == k])]
    return "\n".join(lines)


def test_file_formats_agree(tmp_path, model):
    write_stl(model.mesh, tmp_path / "binary.stl", 1e3)
    # Some CAD programs begin binary files with the word that marks an ASCII one.
    data = (tmp_path / "binary.stl").read_bytes()
    (tmp_path / "solid.stl").write_bytes(b"solid vertex".ljust(80) + data[80:])
    (tmp_path / "ascii.stl").write_text(ascii_stl(model.mesh, 1e3))
    (tmp_path / "car.obj").write_text(obj(model.mesh, 1e3))
    exact = sum(model.volume.values()) * 1e9
    for name in ("binary.stl", "solid.stl", "ascii.stl", "car.obj"):
        mesh = read(tmp_path / name)
        assert len(mesh.faces) == len(model.mesh.faces)
        assert mesh.signed_volume == pytest.approx(exact, rel=1e-6), name
    named = {s.name for s in split(read(tmp_path / "ascii.stl"))[0]}
    assert named == {s.name for s in split(read(tmp_path / "car.obj"))[0]} == set(model.mesh.names)


def test_broken_files_are_refused(tmp_path, model):
    write_stl(model.mesh, tmp_path / "car.stl")
    (tmp_path / "cut.stl").write_bytes((tmp_path / "car.stl").read_bytes()[:5000])
    with pytest.raises(ValueError, match="complete"):
        read(tmp_path / "cut.stl")
    with pytest.raises(ValueError, match="STL"):
        read(__file__)


def test_concave_obj_polygon(tmp_path):
    """An L-shaped prism: a fan from its first corner would cover the notch."""
    outline = [(2, 1), (1, 1), (1, 2), (0, 2), (0, 0), (2, 0)]
    lines = [f"v {x} {y} {z}" for z in (0, 3) for x, y in outline]
    lines += ["f 6 5 4 3 2 1", "f 7 8 9 10 11 12"] + [f"f {i + 1} {(i + 1) % 6 + 1} {(i + 1) % 6 + 7} {i + 7}" for i in range(6)]
    (tmp_path / "l.obj").write_text("\n".join(lines))
    shells, health = split(read(tmp_path / "l.obj"))
    assert health.closed and shells[0].mesh.signed_volume == pytest.approx(9)
    assert measure.silhouette(shells[0].mesh, 1e-3, axis=2) == pytest.approx(3, rel=1e-9)


@pytest.mark.parametrize("unit, scale", cars.UNITS.items())
def test_unit_is_found(tmp_path, model, unit, scale):
    write_stl(model.mesh, tmp_path / "car.stl", 1 / scale)
    found, note = cars.find_unit(read(tmp_path / "car.stl"))
    assert found == unit and "does not state" in note


def test_unknown_unit_warns(model):
    wheel = model.mesh.part(model.mesh.labels == model.mesh.names.index("wheel front left")).placed(scale=1e3)
    assert "unknown" in cars.find_unit(wheel)[1]


def test_health_of_damaged_meshes():
    box = cube()
    _, sound = split(box)
    assert sound.closed and sound.inconsistent_edges == 0 and sound.duplicate_faces == 0
    _, holed = split(box.part(np.arange(12) != 5))
    assert holed.open_edges == 3 and not holed.closed
    faces = box.faces.copy()
    faces[[2, 7]] = faces[[2, 7]][:, ::-1]
    shells, turned = split(Mesh(box.vertices, faces))
    assert turned.inconsistent_edges > 0 and shells[0].mesh.signed_volume == pytest.approx(1)
    shells, twice = split(Mesh(box.vertices, np.concatenate([box.faces, np.roll(box.faces[3:4], 1, axis=1)])))
    assert twice.duplicate_faces == 1 and twice.closed and shells[0].mesh.signed_volume == pytest.approx(1)
    shells, reverse = split(box.flipped())
    assert reverse.reversed_bodies == 1 and shells[0].mesh.signed_volume == pytest.approx(1)


def test_nearly_equal_vertices_are_joined():
    box = cube()
    rng = np.random.default_rng(1)
    points = box.triangles.reshape(-1, 3) + rng.uniform(-1e-6, 1e-6, (36, 3))
    assert split(weld(points, np.arange(36).reshape(-1, 3)))[1].closed


def test_bodies_cavities_and_contacts():
    outer, hollow, core = cube(), cube((.2, .2, .2), (.8, .8, .8)).flipped(), cube((.4, .4, .4), (.6, .6, .6))
    for whole in (merged([outer, hollow, core]), merged([outer, hollow, core]).flipped()):
        shells, health = split(whole)
        assert [round(s.mesh.signed_volume, 9) for s in shells] == [round(1 - 0.6 ** 3, 9), 0.008]
        assert shells[0].cavities == 1 and not health.notes
    # Two solids that share a whole face, and two that share one edge, stay two solids.
    for other in (cube((1, 0, 0), (2, 1, 1)), cube((1, 1, 0), (2, 2, 1))):
        both = merged([outer, other])
        shells, health = split(weld(both.vertices, both.faces))
        assert len(shells) == 2 and health.nonmanifold_edges > 0
        assert all(s.closed and s.mesh.signed_volume == pytest.approx(1) for s in shells)
    assert split(merged([outer, core]))[1].notes            # solid inside solid: counted twice


def test_winding_number():
    assert inside(ball(), [(0, 0, 0), (0.9, 0, 0), (1.1, 0, 0)]) == pytest.approx([1, 1, 0], abs=1e-9)


# --- exact integrals ----------------------------------------------------------------------

def test_moments_against_trimesh():
    """A skewed, shifted ellipsoid: every entry of the tensor is different."""
    skew = np.array([[3, 0.4, 0.1], [0, 1.2, 0.7], [0.2, 0, 0.8]])
    source = ball(level=3)
    mesh = Mesh(source.vertices @ skew.T + (40, -7, 12), source.faces)
    reference = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    m = measure.moments(mesh)
    assert m.volume == pytest.approx(reference.volume, rel=1e-10)
    assert m.centre == pytest.approx(reference.center_mass, rel=1e-10)
    tensor = np.trace(m.second) * np.eye(3) - m.second
    assert tensor == pytest.approx(reference.moment_inertia, rel=1e-8, abs=1e-8)
    assert m.about((0, 0, 1), m.centre + (3, 4, 9)) == pytest.approx(tensor[2, 2] + 25 * m.volume)
    assert measure.area(mesh) == pytest.approx(reference.area, rel=1e-12)


def test_box_and_assembly():
    a, b, c = 2.0, 3.0, 5.0
    m = measure.moments(cube((1, 1, 1), (1 + a, 1 + b, 1 + c)))
    assert np.diag(m.second) == pytest.approx(a * b * c / 12 * np.array([a * a, b * b, c * c]))
    halves = [measure.moments(cube((1, 1, 1), (2, 4, 6))), measure.moments(cube((2, 1, 1), (3, 4, 6)))]
    mass, centre, tensor = measure.inertia([(7 * h.volume, h.centre, 7 * h.second) for h in halves])
    assert mass == pytest.approx(210) and centre == pytest.approx([2, 2.5, 3.5])
    assert np.diag(tensor) == pytest.approx(210 / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b]))


def test_volumes_of_the_block_car(model):
    for k, name in enumerate(model.mesh.names):
        part = measure.moments(model.mesh.part(model.mesh.labels == k))
        assert part.volume == pytest.approx(model.volume[name], rel=1e-12), name
        if name in model.wheel_second:
            assert part.about((0, 1, 0)) == pytest.approx(model.wheel_second[name], rel=1e-12)


def test_facets_cost_volume_and_inertia():
    """A tube: the error of the drawn n-gon falls with n^2 towards the textbook annulus."""
    inner, outer, width = 0.0125, 0.0142, 0.013
    profile = [(inner, 0), (outer, 0), (outer, width), (inner, width)]
    exact = np.pi / 2 * (outer ** 4 - inner ** 4) * width
    error = [1 - known_solids.ring(profile, n)[2] / exact for n in (32, 64, 128)]
    assert error[0] / error[1] == pytest.approx(4, abs=0.05) and error[1] / error[2] == pytest.approx(4, abs=0.05)
    assert error[0] == pytest.approx(2 * (2 * np.pi / 32) ** 2 / 6, rel=0.02)     # twice the loss of volume, as the warning says


def test_sections_and_silhouettes(model):
    sphere = ball(level=4)
    assert measure.silhouette(sphere, 0.005) == pytest.approx(np.pi, rel=3e-3)
    stations = np.linspace(-0.9, 0.9, 7)
    for axis in range(3):
        assert measure.section_areas(sphere, stations, axis) == pytest.approx(np.pi * (1 - stations ** 2), abs=0.02)
        # Behind one another the shadows do not add; side by side they do.
        shifted = [sphere.placed(offset=np.eye(3)[(axis + k) % 3] * 3) for k in (0, 1)]
        assert measure.silhouette(merged([sphere, shifted[0]]), 0.01, axis) == pytest.approx(np.pi, rel=5e-3)
        assert measure.silhouette(merged([sphere, shifted[1]]), 0.01, axis) == pytest.approx(2 * np.pi, rel=5e-3)
    low, high = model.mesh.bounds
    edges = np.linspace(low[0], high[0], 5001)
    slabs = measure.section_areas(model.mesh, (edges[1:] + edges[:-1]) / 2)
    assert slabs.sum() * (edges[1] - edges[0]) == pytest.approx(sum(model.volume.values()), rel=1e-4)


def test_clipped_surface():
    parts = measure.clip(measure.clip(cube().triangles, (1, 0, 0), 0.25), (0, -1, 0), -0.5)
    surface = np.linalg.norm(np.cross(parts[:, 1] - parts[:, 0], parts[:, 2] - parts[:, 0]), axis=1).sum() / 2
    assert surface == pytest.approx(2 * 0.75 * 0.5 + 0.5 + 0.75)      # top and bottom, one end, one side
    assert parts[:, :, 0].min() == 0.25 and parts[:, :, 1].max() == 0.5


# --- voxels -------------------------------------------------------------------------------

def test_voxels_of_a_sphere():
    v = voxel.voxelise(ball(), 0.05, origin=(-1.2, -1.2, -1.2), shape=(48, 48, 48))
    x, y, z = np.meshgrid(*(v.centres(k) for k in range(3)), indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    assert v.solid[r < 0.99].all() and not v.solid[r > 1].any()
    assert v.volume == pytest.approx(4 / 3 * np.pi, rel=0.01) and v.overlap == 0 and v.leaking == 0


def test_rays_through_edges_and_corners():
    """Cell centres on the cube's own edges and face diagonals: each is counted once, never twice."""
    v = voxel.voxelise(cube((0, 0, 0), (8, 8, 8)), 1.0, origin=(-2.5, -2.5, -2.5), shape=(13, 13, 13))
    assert v.leaking == 0 and v.solid.sum() == 8 ** 3
    turned = ball(level=2).placed(scale=4.0)
    assert voxel.voxelise(turned, 1.0, origin=(-5.5, -5.5, -5.5), shape=(11, 11, 11)).leaking == 0


def test_overlap_and_leaks():
    both = merged([cube(), cube((0.5, 0, 0), (1.5, 1, 1))])
    v = voxel.voxelise(both, 0.05)
    assert v.volume == pytest.approx(1.5) and v.overlap == pytest.approx(0.5)
    sphere = ball(level=3)
    whole = voxel.voxelise(sphere, 0.05)
    torn = voxel.voxelise(sphere.part(np.arange(len(sphere.faces)) % 97 != 0), 0.05)
    assert torn.leaking > 0 and torn.solid.sum() == pytest.approx(whole.solid.sum(), rel=0.01)


def test_car_voxels(analysed):
    v = voxel.voxelise(analysed.mesh, 0.5e-3)
    assert v.leaking == 0 and v.overlap == 0
    assert v.volume == pytest.approx(analysed.mesh.signed_volume, rel=0.01)
    assert v.solid.any(axis=0).sum() * v.cell ** 2 == pytest.approx(analysed.frontal_area, rel=0.01)
    assert v.centres(2)[np.flatnonzero(v.solid.any(axis=(0, 1)))[0]] < 0.5e-3        # wheels stand on z = 0


def test_flow_grid_does_not_know_left_from_right(analysed):
    """At 1 mm the inner faces of the front wheels pass through cell centres, and only one side used to get those cells."""
    solid = analysed.flow_grid(1e-3)[0].solid
    assert (solid == solid[:, ::-1]).all()


def test_flow_grid(analysed):
    v, wheels = analysed.flow_grid(0.5e-3)
    assert v.origin[2] == 0 and v.solid.shape[1] % 2 == 0 and v.solid[:, :, 0].any()
    assert v.solid[-1].any() and len(v.solid) * v.cell == pytest.approx(0.052 + 0.107 + 0.065)      # nose to cartridge end
    x, y, z = np.meshgrid(*((np.arange(n) + 0.5) * v.cell for n in v.solid.shape), indexing="ij", sparse=True)
    turning = sum((np.hypot(x - w["x"], z - w["z"]) <= w["radius"]) & (abs(y - w["y"]) <= w["width"] / 2) & v.solid for w in wheels)
    axles = np.pi * 0.0015 ** 2 * sum(w["width"] for w in wheels)       # the pins inside the hubs are cells of the wheels too
    exact = sum(b.moments.volume for w in analysed.wheels for b in w.bodies) + axles
    assert turning.max() == 1 and turning.sum() * v.cell ** 3 == pytest.approx(exact, rel=0.1)


# --- the car ------------------------------------------------------------------------------

def test_wheels_and_chamber(model, analysed):
    shape = known_solids.Shape()
    assert [(w.axle, w.side) for w in analysed.wheels] == [("front", "left"), ("front", "right"), ("rear", "left"), ("rear", "right")]
    for w in analysed.wheels:
        name = f"wheel {w.axle} {w.side}"
        assert 2e3 * w.radius == pytest.approx(shape.wheel_diameter, abs=1e-6)
        assert w.inertia == pytest.approx(1150 * model.wheel_second[name], rel=1e-9)
        assert w.inertia_factor == pytest.approx(model.wheel_second[name] / model.volume[name] / w.radius ** 2, rel=1e-9)
        assert w.contact_width * 1e3 == pytest.approx((shape.front_wheel if w.axle == "front" else shape.rear_wheel)[1])
        assert w.facets == shape.facets and w.run_out < 1e-9
    assert analysed.wheelbase * 1e3 == pytest.approx(shape.wheelbase)
    c = analysed.chamber
    assert [c.diameter * 1e3, c.depth * 1e3, c.cartridge_end[2] * 1e3, c.angle_deg] == pytest.approx([18.2, 50, 35, 0], abs=1e-6)
    roles = [b.role for b in analysed.bodies]
    assert [roles.count(r) for r in ("wheel", "axle", "body", "cartridge")] == [4, 3, 1, 0]


def test_any_orientation_gives_the_same_car(model, analysed):
    turns = list(Rotation.create_group("O"))[::5] + [Rotation.from_euler("xyz", (20, -35, 110), degrees=True)]
    for turn in turns:
        found = cars.analyse(model.mesh.placed(turn.as_matrix(), (0.3, -0.2, 0.1), 1e3), unit="mm", density=DENSITY)
        assert found.mass_properties[1] == pytest.approx(analysed.mass_properties[1], abs=1e-9)
        assert found.mass_properties[2] == pytest.approx(analysed.mass_properties[2], abs=1e-12)
        assert found.frontal_area == pytest.approx(analysed.frontal_area, rel=1e-3)
        assert found.chamber.closed == pytest.approx(analysed.chamber.closed, abs=1e-9)


def test_tilted_chamber_and_unequal_wheels(model):
    """The body turned by 2 degrees in the car, and front wheels 1 mm smaller: the car is put back on the track."""
    turn = Rotation.from_euler("y", -2, degrees=True).as_matrix()       # raises the rear end
    parts = [model.mesh.part(model.mesh.labels == k) for k in range(len(model.mesh.names))]
    moved = []
    for name, part in zip(model.mesh.names, parts):
        if name == "body":
            part = part.placed(turn, (0, 0, 0.002))
        if name.startswith("wheel front"):
            hub = np.array([0, part.vertices[:, 1].mean(), 0.0142])
            part = Mesh((part.vertices - hub) * (27.4 / 28.4, 1, 27.4 / 28.4) + hub, part.faces, part.labels, part.names)
        moved.append(part)
    found = cars.analyse(merged(moved), unit="m")
    tilt = np.degrees(np.arcsin(0.5 / 130))         # axles at one height, radii 0.5 mm apart: the car must nose down
    assert found.chamber.angle_deg == pytest.approx(2 + tilt, abs=1e-3)
    assert [w.centre[2] - w.radius for w in found.wheels] == pytest.approx([0] * 4, abs=1e-9)


def test_without_a_chamber_the_low_end_is_the_front(model):
    solid, _ = known_solids.loft([(-0.016, 0.009, 0.005, 0.022), (0.156, 0.013, 0.022, 0.048)])
    others = model.mesh.part(model.mesh.labels != model.mesh.names.index("body"))
    turned = merged([solid, others]).placed(np.diag([-1.0, -1.0, 1.0]))
    found = cars.analyse(turned, unit="m")
    assert found.chamber is None and any("No cartridge chamber" in w for w in found.warnings)
    assert found.mesh.bounds[0][0] == pytest.approx(-0.052)
    assert {c.article for c in rules.check(found, 1e-3)}.isdisjoint({"T5.1", "T5.2", "T5.3"})


def test_solid_cartridge_and_bearing_are_recognised(model):
    def turned_about_x(profile):
        mesh, _, _ = known_solids.ring(profile, 64)
        return mesh.placed(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    pack = turned_about_x([(0.001, 0), (0.009, 0), (0.009, 0.065), (0.001, 0.065)]).placed(offset=(0.107, 0, 0.035))
    sleeve, _, _ = known_solids.ring([(0.0032, 0.024), (0.0034, 0.024), (0.0034, 0.030), (0.0032, 0.030)], 64, (0, 0.0142))
    found = cars.analyse(merged([model.mesh, pack, sleeve]), unit="m", density=DENSITY)
    assert [b.role for b in found.bodies].count("cartridge") == 1
    assert found.chamber.depth == pytest.approx(0.050) and any("contains a cartridge" in w for w in found.warnings)
    assert len(next(w for w in found.wheels if (w.axle, w.side) == ("front", "right")).bodies) == 2
    assert found.mass_properties[0] == pytest.approx(sum(b.mass for b in found.bodies if b.role != "cartridge"))


def test_one_united_body_is_refused(model):
    body = model.mesh.part(model.mesh.labels == 0)
    with pytest.raises(ValueError, match="separate"):
        cars.analyse(body, unit="m")


@pytest.mark.parametrize("angle", [0, 3])
def test_axle_loads(analysed, angle):
    """Forces and moments about a point of the track, with the inertia force at the centre of mass and the wheels' spin-up."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    old = analysed.chamber
    car = replace(analysed, chamber=replace(old, opening=old.closed + old.depth * np.array([c, 0, s])))
    thrust, pack = 5.2, 29.588889e-3
    mass, centre, _ = car.mass_properties
    total = mass + pack
    middle = old.closed + 0.0325 * np.array([c, 0, s])
    g = (mass * centre + pack * middle) / total
    spin, radius = car.rotational_mass, car.wheels[0].radius
    acceleration = thrust * c / (total + spin)              # forward, along -x
    front, rear = car.axle_loads(thrust)
    forces = [(old.closed + 0.065 * np.array([c, 0, s]), (-thrust * c, 0, -thrust * s)), (g, (total * acceleration, 0, -total * GRAVITY)),
              ((0, 0, 0), (0, 0, front)), ((car.wheelbase, 0, 0), (0, 0, rear)), ((0, 0, 0), (spin * acceleration, 0, 0))]
    about = np.array([0.4, 0, 0])
    moment = sum(np.cross(np.asarray(point) - about, force) for point, force in forces)
    moment[1] += spin * radius * acceleration               # wheels rolling towards -x turn about -y
    assert sum(f[2] for _, f in forces) == pytest.approx(0, abs=1e-12) and sum(f[0] for _, f in forces) == pytest.approx(0, abs=1e-12)
    assert moment == pytest.approx([0, 0, 0], abs=1e-9)
    axle, limit = car.lifting_thrust()
    assert axle == "rear" and car.axle_loads(limit)[1] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("tip", [0.0, 4.0])
def test_material_behind_the_closed_end(tip):
    """A block with a bore 2 mm from its front face; a drill's tip goes `tip` mm deeper than the wall."""
    from sim4stem.geometry.mesh import Mesh, merged
    block, volume = known_solids.loft([(0, 20, 0, 60), (60, 20, 0, 60)])
    bored, _ = known_solids.bore(block, volume, 2.0 + tip, 9.1, 30.0, 96)
    points = bored.vertices.copy()
    points[-1, 0] -= tip                                        # the middle of the closed end
    for mesh in (Mesh(points, bored.faces), Mesh(points, bored.faces).placed(np.diag([-1.0, -1.0, 1.0]))):
        mesh = mesh.placed(scale=1e-3)
        assert cars.chamber_end(mesh, cars.find_chamber(mesh)) == pytest.approx(2e-3, abs=2e-6)
    lid, _ = known_solids.loft([(-9, 20, 0, 60), (-7, 20, 0, 60)])   # a plate further on is not the end of the chamber
    mesh = merged([Mesh(points, bored.faces), lid]).placed(scale=1e-3)
    assert cars.chamber_end(mesh, cars.find_chamber(mesh)) == pytest.approx(2e-3, abs=2e-6)


def test_rules_on_the_block_car(analysed):
    results = rules.check(analysed)
    assert [c.article for c in results if not c.inside] == []


@pytest.mark.parametrize("change, article, value", [
    ({"wheelbase": 141.0}, "T7.3", 141.0), ({"wheel_diameter": 27.6}, "T7.5", 27.6), ({"front_wheel": (18.0, 13.0)}, "T7.2.1", 36.0),
    ({"rear_wheel": (18.0, 14.5)}, "T7.4.2", 14.5), ({"chamber_diameter": 18.8}, "T5.1", 18.8), ({"chamber_from": 110.0, "chamber_depth": 44.0}, "T5.3", 44.0),
    ({"chamber_height": 29.0}, "T5.2", 29.0), ({"pod_half_width": 24.0}, "T4.2", -3.5),
])
def test_rules_notice_each_change(change, article, value):
    changed = cars.analyse(known_solids.build(replace(known_solids.Shape(), **change)).mesh, unit="m")
    found = rules.check(changed, 0.5e-3 if article == "T4.2" else 1e-3)
    hits = [c for c in found if c.article == article]
    assert any(c.inside is False and c.value == pytest.approx(value, abs=0.01 if article != "T4.2" else 0.5) for c in hits)


# --- into the engine ----------------------------------------------------------------------

def test_missing_inputs_are_not_invented(model):
    bare = cars.analyse(model.mesh, unit="m")
    assert bare.mass_properties is None and bare.rotational_mass is None
    assert bare.wheels[0].inertia_factor > 0.6             # shape alone gives this much
    text = " ".join(cars.missing(bare))
    assert "Drag" in text and "incline" in text and "body" in text
    with pytest.raises(ValueError, match="inertia"):
        cars.engine_car(bare, 0.985, 2.25, mass_g=49)
    with pytest.raises(TypeError):
        cars.engine_car(bare)
    weighed = cars.analyse(model.mesh, unit="m", weighed={"wheel": 1.8})
    assert [w.mass for w in weighed.wheels] == pytest.approx([1.8e-3] * 4)
    with pytest.raises(ValueError, match="mass_g"):
        cars.engine_car(weighed, 0.985, 2.25)
    assert cars.engine_car(weighed, 0.985, 2.25, mass_g=49.0).mass_g == 49.0


def test_from_file_to_finish_time(tmp_path, model, capsys):
    """Mesh to finish time, against a Car typed in from the closed-form masses and inertias."""
    write_stl(model.mesh, tmp_path / "car.stl", 1e3)
    density = {n: DENSITY["wheel" if n.startswith("wheel") else "axle" if n.startswith("axle") else n if n == "body" else "*"] for n in model.volume}
    mass = sum(density[n] * v * 1e6 for n, v in model.volume.items())
    radius = 0.0142
    spin = sum(1150 * j for j in model.wheel_second.values()) / radius ** 2
    typed = Car(mass, 0.985, 2.25, 28.4, spin * radius ** 2 / 4 * 1e7)
    found = cars.engine_car(cars.analyse(tmp_path / "car.stl", density=DENSITY), 0.985, 2.25)
    assert found.mass_g == pytest.approx(mass, rel=1e-6) and found.rotational_kg == pytest.approx(spin, rel=1e-6)
    times = [race(c, paper.cartridge(), step=5e-3, rtol=1e-7).finish_time for c in (typed, found)]
    assert times[0] == pytest.approx(times[1], abs=1e-6)
    report.main([str(tmp_path / "car.stl"), "--weighed", "wheel=1.8", "--mass", "49.4"])
    printed = capsys.readouterr().out
    assert "No finish time" in printed and "Drag force" in printed


# --- design values and the cutter ---------------------------------------------------------

def test_skin_matches_a_rebuilt_car(model, analysed):
    """Thinning the rims by 0.1 mm from inside, by the face values and by building the car again."""
    slope = design.slopes(cars.engine_car(analysed, 0.985, 2.25), paper.cartridge())
    predicted = 0.0
    values = {s.name: s for s in design.skin(analysed, slope)}
    for w in analysed.wheels:
        body = w.bodies[0]
        reach = np.hypot(*(body.mesh.triangles - w.centre).mean(axis=1)[:, [0, 2]].T)
        sideways = np.abs(body.mesh.area_vectors[:, 1]) < 1e-12
        rim = sideways & (np.abs(reach - 0.0134) < 2e-4)
        predicted += 0.1 * values[body.name].time[rim].sum()
    thinner = cars.analyse(known_solids.build(replace(known_solids.Shape(), rim=0.7)).mesh, unit="m", density=DENSITY)
    time = race(cars.engine_car(thinner, 0.985, 2.25), paper.cartridge(), step=5e-3, rtol=1e-7).finish_time
    gained = (slope.finish_time - time) * 1e3
    assert gained > 5 and predicted == pytest.approx(gained, rel=0.03)


def groove(width):
    """A block 20 mm wide and 10 mm high with a groove 5 mm deep, from three boxes."""
    return merged([cube((0, 0, 0), (1, 20, 5)), cube((0, 0, 5), (1, 10 - width / 2, 10)), cube((0, 10 + width / 2, 5), (1, 20, 10))]).placed(scale=1e-3)


def test_cutter_leaves_the_known_corners():
    """A square groove cut from above keeps two fillets of r^2 (1 - pi/4); one narrower than the ball is not cut to its floor."""
    radius, exact = 3.0, 2 * 3.0 ** 2 * (1 - np.pi / 4)
    for cell in (0.25, 0.125):
        left = design.uncut(groove(10), cell * 1e-3, 2 * radius * 1e-3, ("top",))
        area = left.volume * 1e9                    # the groove is 1 mm long
        assert exact * (1 - 1.3 * cell / (0.43 * radius)) < area < exact
    left = design.uncut(groove(4), 0.2e-3, 6e-3, ("top",))
    # Between edges 4 mm apart the ball hangs sqrt(r^2 - 2^2) above its centre line, 0.76 mm deep in the middle.
    x = np.linspace(-2, 2, 4001)
    assert left.volume * 1e9 == pytest.approx(np.trapezoid(5 - np.sqrt(9 - x * x) + np.sqrt(5), x), rel=0.05)


def test_the_block_car_can_be_cut_from_two_sides(analysed):
    left, grams = design.machining(analysed, 0.5e-3)
    assert grams == pytest.approx(left.volume * 190 * 1e3) and 0 < grams < 0.05
