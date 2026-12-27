# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.figures [name ...]: draw the pictures again, into docs/images."""

import argparse
from pathlib import Path

from .physics import CHARTS


def main(argv=None):
    from . import air, forces, shape
    drawn = {**CHARTS, **forces.PICTURES, **shape.PICTURES, **air.PICTURES}
    parser = argparse.ArgumentParser(prog="python -m sim4stem.figures", description="Simulate again and draw the pictures of the README.")
    parser.add_argument("names", nargs="*", metavar="name", help=f"{', '.join(drawn)}; all of them if none is named")
    parser.add_argument("--folder", type=Path, default=Path("docs/images"))
    given = parser.parse_args(argv)
    unknown = [name for name in given.names if name not in drawn]
    if unknown:
        parser.error(f"no picture {', '.join(unknown)}; there is {', '.join(drawn)}")
    given.folder.mkdir(parents=True, exist_ok=True)
    for name in given.names or drawn:
        drawn[name](given.folder)


if __name__ == "__main__":
    main()
