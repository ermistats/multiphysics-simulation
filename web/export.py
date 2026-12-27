# © 2026 Ermis Tatsis. All rights reserved.
"""Write the data files of the browser wind tunnel, from the repository's root:

    PYTHONPATH=src .venv/bin/python web/export.py car           private/car.json, your own car as solid cells. Git ignores it
    PYTHONPATH=src .venv/bin/python web/export.py block         check.json, a block on wheels for check.html
    PYTHONPATH=src .venv/bin/python web/export.py reference     reference.json, what the Metal solver gives for the block (needs a GPU)

The mask is `CarGeometry.flow_grid`, packed to bits and compressed; 0.5 mm cells serve every
resolution of the page. The reference is the block on 3 mm cells from uniform wind without
noise, with 32-bit storage: check.html repeats it and shows the differences.
"""

import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CELL, COARSEN = 0.5e-3, 6
STEPS, SAMPLE, STRIDE = 400, 50, (12, 8, 8)


def _text(array):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(array).tobytes(), 9)).decode()


def packed(geometry):
    voxels, wheels = geometry.flow_grid(CELL)
    end = geometry.chamber.opening - voxels.origin
    return {"cell": CELL, "shape": voxels.solid.shape, "wheels": [{k: round(v, 9) for k, v in w.items()} for w in wheels],
            "cartridge": [round(float(v), 6) for v in end],         # where it leaves the body, for its paint
            "mask": _text(np.packbits(voxels.solid))}


def car():
    from sim4stem.geometry.own import own_car
    return packed(own_car())


def block():
    sys.path.insert(0, str(HERE.parent / "tests"))
    import known_solids
    from sim4stem.geometry.car import analyse
    return packed(analyse(known_solids.build().mesh, unit="m"))


def wind(car):
    """The Metal wind tunnel round the block, started without noise."""
    from sim4stem.cfd.shapes import Wheel
    from sim4stem.cfd.tunnel import WindTunnel
    bits = np.frombuffer(zlib.decompress(base64.b64decode(car["mask"])), np.uint8)
    solid = np.unpackbits(bits, count=int(np.prod(car["shape"]))).reshape(car["shape"]).astype(bool)
    made = WindTunnel(solid, car["cell"], COARSEN, wheels=[Wheel(**w) for w in car["wheels"]])
    made.lattice.set_state(np.array([made.lattice_speed, 0.0, 0.0]))
    return made


def reference(car):
    made = wind(car)
    force, _, _ = made.lattice.run(STEPS, SAMPLE, made.on)
    velocity, excess = made.lattice.observe()
    field = np.concatenate([velocity, excess[..., None]], axis=-1)[tuple(slice(0, None, s) for s in STRIDE)]
    return {"coarsen": COARSEN, "steps": STEPS, "sample": SAMPLE, "stride": STRIDE, "shape": made.lattice.shape,
            "force": force.sum(axis=1).tolist(), "field": _text(field.astype("<f4"))}


if __name__ == "__main__":
    made = {"car": car, "block": block, "reference": lambda: reference(json.loads((HERE / "check.json").read_text()))}
    where = {"car": HERE / "private" / "car.json", "block": HERE / "check.json", "reference": HERE / "reference.json"}
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in made:
        raise SystemExit(__doc__)
    where[what].parent.mkdir(exist_ok=True)
    where[what].write_text(json.dumps(made[what](), separators=(",", ":")) + "\n")
