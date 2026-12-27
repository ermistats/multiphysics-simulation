# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.figures.blender --data out/car --tag fine [name ...]: draw the car and its air again."""

import argparse
import signal
import sys
from pathlib import Path
import tempfile
import time

from . import film, studio
from .pictures import PICTURES, Case


def main(argv=None):
    drawn = {**PICTURES, "film": film.film}
    parser = argparse.ArgumentParser(prog="python -m sim4stem.figures.blender", description="Pictures and a film of the air round a car, from the solver's files.")
    parser.add_argument("names", nargs="*", metavar="name", help=f"{', '.join(drawn)}; all of them if none is named")
    parser.add_argument("--data", type=Path, required=True, help="folder with flow_<tag>.npz, surface_<tag>.npz and film_<tag>/")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--car", type=Path, help="folder with geometry.pkl and parts.json; default: private/ and the name of the data folder")
    parser.add_argument("--folder", type=Path, default=Path("docs/images"))
    parser.add_argument("--scratch", type=Path, help="keep what Blender reads and writes here")
    parser.add_argument("--width", type=int, default=studio.SIZE[0])
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--frames", type=int, help="draw at most this many new frames of the film and stop; run again to go on")
    parser.add_argument("--film-width", type=int, default=film.SIZE[0])
    parser.add_argument("--film-samples", type=int, default=16)
    parser.add_argument("--instants", type=int, help="only the first so many instants of the film")
    parser.add_argument("--so-far", action="store_true", help="draw nothing and put the film together from the frames that are there")
    parser.add_argument("--processor", action="store_true", help="draw without the graphics card")
    given = parser.parse_args(argv)
    unknown = [name for name in given.names if name not in drawn]
    if unknown:
        parser.error(f"no picture {', '.join(unknown)}; there is {', '.join(drawn)}")
    given.folder.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))         # so that Blender is stopped with us and not left behind
    with tempfile.TemporaryDirectory() as spare:
        scratch = given.scratch or Path(spare)
        scratch.mkdir(parents=True, exist_ok=True)
        case = Case(given.data, given.tag, given.car or Path("private") / given.data.name, scratch,
                    (given.width, round(given.width * 9 / 16 / 2) * 2), given.samples, "CPU" if given.processor else "GPU")
        for name in given.names or drawn:
            studio.room(scratch)
            start = time.time()
            if name in PICTURES:
                studio.keep(PICTURES[name](case), given.folder / f"car-{name}.jpg")
            else:
                film.film(case, given.folder, given.frames, (given.film_width, round(given.film_width * 9 / 32) * 2), given.film_samples, given.instants, given.so_far)
            print(f"{name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
