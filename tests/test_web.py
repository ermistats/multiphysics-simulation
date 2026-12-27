# © 2026 Ermis Tatsis. All rights reserved.
"""The browser wind tunnel in web/: its data, its kernels and its grid against the Python and Metal originals.

The kernels themselves run only in a browser: web/check.html repeats a Metal run and three known flows.
"""

import base64
import importlib.util
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from sim4stem.cfd import tunnel
from sim4stem.cfd.shapes import Wheel
from sim4stem.geometry import car as cars, mesh
import known_solids

ROOT = Path(__file__).parents[1]
WEB = ROOT / "web"
METAL = (ROOT / "src/sim4stem/cfd/kernels.metal").read_text()
WGSL = (WEB / "lattice.wgsl").read_text()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False


@pytest.fixture(scope="module")
def shipped():
    return json.loads((WEB / "check.json").read_text())


@pytest.fixture(scope="module")
def solid(shipped):
    bits = np.frombuffer(zlib.decompress(base64.b64decode(shipped["mask"])), np.uint8)
    return np.unpackbits(bits, count=int(np.prod(shipped["shape"]))).reshape(shipped["shape"]).astype(bool)


@pytest.fixture(scope="module")
def geometry():
    return cars.analyse(known_solids.build().mesh, unit="m")


def node(script, *inputs):
    return subprocess.run(["node", "--input-type=module", "-e", script, *map(str, inputs)], capture_output=True, check=True, cwd=WEB).stdout


def test_the_block_of_the_check_page_is_the_one_of_the_tests(shipped, solid, geometry):
    voxels, wheels = geometry.flow_grid(shipped["cell"])
    assert (voxels.solid == solid).all()
    for kept, made in zip(shipped["wheels"], wheels, strict=True):
        assert kept == pytest.approx(made, abs=1e-8)


def plain(code):
    """Code without the things in which Metal and WGSL are spelt differently."""
    code = re.sub(r"//.*", "", code).replace("(*f)", "f").replace("rr", "oo")
    code = re.sub(r"\br\b", "o", code)
    return re.sub(r"\s|(?<=\d)\.0(?!\d)|(?<=[\d.])f\b", "", code)


def test_collision_is_the_metal_one():
    """Every formula of the WGSL collision stands in the Metal file too."""
    body = re.sub(r"\bd([ab])\b", r"\1", plain(WGSL[WGSL.index("fn collide("):WGSL.index("fn reflected(")]).replace("letd", "let d"))
    metal = plain(METAL).replace("float3(xx", "vec3(xx")
    found = [f for f in re.findall(r"=[^;=]+(?=;)", body) if len(f) > 13 and not f.startswith(("=forward", "=backward", "=select", "=limited"))]
    found += re.findall(r"select\([01],(.+?),thin\)", body)
    # The fourth-order cumulants are added in another place of the Metal file.
    late = r"(\+c[xyz]{2}|-A\*\(d.\+d.\))$"
    found = [re.sub(late, "", f) for f in found] + [m[0] for f in found if (m := re.search(r"-A\*.*$", f))]
    assert len(found) > 28
    assert [f for f in found if f not in metal] == []


def test_constants_match_metal():
    metal, wgsl = plain(METAL), plain(WGSL)
    assert re.search(r"LIMITER=([\d.]+)", metal)[1] == re.search(r"LIMITER=([\d.]+)", wgsl)[1]
    flags = re.findall(r"(FLUID|NEAR_WALL|GHOST|SOLID)=(\d+)", metal)
    assert len(flags) == 4 and all(f"const{name}={value}u;" in wgsl for name, value in flags)
    assert "W1[3]={1/6,2/3,1/6}" in metal and "select(1/6,2/3,i==1)" in wgsl
    assert "K1[3]={1,0,1/3}" in metal and "select(select(1/3,0,i==1),1,i==0)" in wgsl
    assert "STORED=32768" in metal and "STORED = 32768.0" in (WEB / "lattice.js").read_text()


class Kept:
    """Stands in for the Metal lattice and only keeps what it is given."""

    def __init__(self, labels, viscosity, walls, faces, **settings):
        self.labels, self.viscosity, self.walls, self.faces, self.settings = labels, viscosity, walls, faces, settings

    def set_state(self, *_):
        pass


GRID = """
import { readFileSync, writeFileSync } from 'node:fs';
import { distances, tunnel, withDiscs } from './tunnel.js';
const [, from, to] = process.argv, { shape, cell, wheels } = JSON.parse(readFileSync('check.json'));
const solid = new Uint8Array(readFileSync(from)), made = tunnel({ solid, shape, cell }, distances({ solid, shape }), 6, wheels);
writeFileSync(to, Buffer.concat([Buffer.from(made.labels), Buffer.from(made.cells.buffer)]));
writeFileSync(to + 'discs', withDiscs({ solid, shape, cell, wheels }).solid);
const { labels, distance, cells, near, links, ...rest } = made;
console.log(JSON.stringify({ ...rest, near: near.length, links: links.length / 2 }));
"""


@needs_node
@pytest.mark.filterwarnings("ignore:Cells of")
def test_browser_builds_the_same_tunnel(shipped, solid, tmp_path, monkeypatch):
    monkeypatch.setattr(tunnel, "Lattice", Kept)
    made = tunnel.WindTunnel(solid, shipped["cell"], 6, wheels=[Wheel(**w) for w in shipped["wheels"]])
    (tmp_path / "solid").write_bytes(solid.astype(np.uint8).tobytes())
    found = json.loads(node(GRID, tmp_path / "solid", tmp_path / "grid"))
    data, labels = np.fromfile(tmp_path / "grid", np.uint8), made.lattice.labels
    assert tuple(found["shape"]) == labels.shape and tuple(found["faces"]) == tuple(made.lattice.faces)
    assert (data[:labels.size] == labels.ravel()).all()
    packed = data[labels.size:].view(np.uint16)[:labels.size]
    distance = np.round(made.lattice.settings["distance"] * 64).ravel()
    distance = np.where(labels.ravel() > 0, np.clip(distance, -127, 0), np.clip(distance, 6, 127))
    assert ((packed >> 8).astype(np.uint8).view(np.int8) == distance).all()
    assert ((packed & 255 >= 16) == (labels.ravel() > 0)).all() and (packed & 255 == 1).sum() == found["near"]
    assert found["viscosity"] == pytest.approx(made.lattice.viscosity) and found["sponge"] == made.lattice.settings["sponge"]
    assert found["frontal"] == pytest.approx(made.frontal_area)
    centres = np.meshgrid(*[(np.arange(n) + 0.5) * shipped["cell"] for n in shipped["shape"]], indexing="ij", sparse=True)
    discs = np.logical_or.reduce([solid, *(Wheel(**w).mask(*centres) for w in shipped["wheels"])])
    assert (np.fromfile(tmp_path / "griddiscs", np.uint8) == discs.ravel()).all()
    for mine, wall in zip(found["walls"], made.lattice.walls, strict=True):
        for name in ("velocity", "rotation", "centre"):
            assert mine.get(name, (0, 0, 0)) == pytest.approx(getattr(wall, name), abs=1e-9)


READ = """
import { readFileSync, writeFileSync } from 'node:fs';
import { carFrom, gridOf } from './shape.js';
const data = readFileSync(process.argv[1]), car = carFrom(data.buffer.slice(data.byteOffset, data.byteOffset + data.length));
const { solid, shape, wheels, leaking } = gridOf(car);
writeFileSync(process.argv[2], solid);
console.log(JSON.stringify({ shape, wheels, leaking, unit: car.unit }));
"""


@needs_node
def test_browser_reads_an_stl_like_python(geometry, tmp_path):
    """The test car, lying on its back with its length along y, comes out as the same solid cells."""
    turn = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
    mesh.write_stl(known_solids.build().mesh.placed(turn, (0.3, 0.1, 0.7)), tmp_path / "car.stl", 1000)
    found = json.loads(node(READ, tmp_path / "car.stl", tmp_path / "solid"))
    voxels, wheels = geometry.flow_grid(0.5e-3, cartridge=False)
    mine = np.fromfile(tmp_path / "solid", np.uint8).reshape(found["shape"]).astype(bool)
    assert found["unit"] == "mm" and found["leaking"] == 0 and mine.shape[1:] == voxels.solid.shape[1:]
    assert (mine != voxels.solid[:len(mine)]).mean() < 1e-4 and not voxels.solid[len(mine):].any()     # the file rounds to 32 bits
    for w in wheels:
        assert any(m == pytest.approx(w, abs=2e-6) for m in found["wheels"])


def test_page_asks_nothing_of_the_network():
    page = (WEB / "index.html").read_text()
    assert "default-src 'self'" in page
    for file in WEB.iterdir():
        if file.suffix in (".html", ".js", ".css", ".wgsl", ".svg"):
            assert set(re.findall(r"https?://[^\s\"'<>]+", file.read_text())) <= {"http://www.w3.org/2000/svg"}, file.name


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Cells of")
@pytest.mark.skipif(not GPU, reason="needs a Metal GPU")
def test_reference_is_what_metal_gives(shipped):
    """If this fails the solver has changed: write reference.json again and open check.html."""
    spec = importlib.util.spec_from_file_location("export", WEB / "export.py")
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    kept, made = json.loads((WEB / "reference.json").read_text()), export.reference(shipped)
    assert np.array(made["force"]) == pytest.approx(np.array(kept["force"]), abs=1e-3)
