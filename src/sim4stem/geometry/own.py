# © 2026 Ermis Tatsis. All rights reserved.
"""The car that the pictures and the wind tunnel use: your own 3D file.

It is looked for in $SIM4STEM_CAR, then in private/, which git ignores. The analysis of a detailed car takes half a
minute, so its result is kept beside the file and made again when the file or the code of geometry/ changes.
"""

from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import pickle

from . import car as cars
from .mesh import read

KINDS = (".blend", ".stl", ".obj")
FOLDER = Path("private")


def own_file():
    """The path of the car's 3D file."""
    given = os.environ.get("SIM4STEM_CAR")
    if given:
        if not Path(given).exists():
            raise FileNotFoundError(f"$SIM4STEM_CAR is {given}, and there is no such file.")
        return Path(given)
    found = sorted(p for kind in KINDS for p in FOLDER.glob(f"*/*{kind}")) + sorted(p for kind in KINDS for p in FOLDER.glob(f"*{kind}"))
    if len(found) != 1:
        problem = "holds no car" if not found else f"holds {len(found)} cars, and one is needed"
        raise FileNotFoundError(f"{FOLDER}/ {problem}. Put your .blend, .stl or .obj there, or set SIM4STEM_CAR to its path.")
    return found[0]


ANALYSIS = ("blend", "car", "distance", "measure", "mesh", "voxel")         # the modules that the analysis runs through: a change in one makes it anew


@cache
def own_car():
    """The CarGeometry of your car. It has no densities: a 3D file does not say what things weigh."""
    file = own_file()
    kept = file.with_name(f"{file.stem}-analysed.pkl")
    code = sha256(b"".join(Path(__file__).with_name(f"{name}.py").read_bytes() for name in ANALYSIS)).hexdigest()
    stamp = (file.name, file.stat().st_size, file.stat().st_mtime_ns, code)        # what the code says, not when it was saved: a second copy of the repository gets the same
    if kept.exists():
        with kept.open("rb") as held:           # written by this function into the user's own private folder
            if pickle.load(held) == stamp:
                return pickle.load(held)
    geometry = cars.analyse(read(file), unit="m" if file.suffix == ".blend" else None)
    with kept.open("wb") as out:
        pickle.dump(stamp, out)
        pickle.dump(geometry, out)
    return geometry
