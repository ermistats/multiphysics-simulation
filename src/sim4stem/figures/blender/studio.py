# © 2026 Ermis Tatsis. All rights reserved.
"""From arrays to a finished picture: files for scene.py, a run of Blender, and the title and scale on top.

Colours are looked up here, so that the scale beside a picture and the things in it use the same table.
"""

import json
from pathlib import Path
import shutil

from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ...geometry.blend import run_script
from ..style import plt

SIZE = 2400, 1350                                               # px
INK, QUIET = "#f2f3f5", "#aab0ba"
VOID = 0.02                                                     # linear light of a surface without data
SPEED = LinearSegmentedColormap.from_list("speed", ["#0b2f66", "#1757ac", "#338ced", "#84b9f3", "#eef6ff"])        # one hue, dark to light
POLES = LinearSegmentedColormap.from_list("poles", ["#1757ac", "#338ced", "#9dc8f7", "#d3d5d9", "#f3a9a0", "#eb6263", "#b52a2c"])     # neutral middle
START = "import sys; sys.path.insert(0, sys.argv[sys.argv.index('--') + 1]); import scene"


THREADS = 6                                                     # of the processor, when it draws: half of this machine's
ROOM = 3.0e9                                                    # bytes that must stay free on the disk


def room(folder):
    """Stop before the disk is full: other work on the machine needs it, and so does the memory it swaps out."""
    free = shutil.disk_usage(folder).free
    if free < ROOM:
        raise OSError(f"Only {free / 1e9:.1f} GB free on the disk. Nothing more is drawn below {ROOM / 1e9:.1f} GB.")


def linear(colour):
    """sRGB (0 to 1) as light."""
    colour = np.asarray(colour, float)
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def shade(values, palette, low, high):
    """Linear light for each value on a scale. The ends of the scale hold what lies beyond them; no value (nan) is dark grey."""
    place = (np.asarray(values, float) - low) / (high - low)
    light = linear(palette(np.clip(np.nan_to_num(place), 0, 1))[..., :3])
    return np.where(np.isnan(place)[..., None], VOID, light).astype(np.float32)


def stops(palette, count=9):
    """The palette as (place, linear colour) for a shader."""
    return [(float(p), [float(c) for c in linear(palette(p)[:3])]) for p in np.linspace(0, 1, count)]


class Set:
    """What stands in the studio for one picture or film. Files go to `folder` and are named as they come."""

    def __init__(self, folder, car=None, **job):
        self.folder, self.job, self.count = Path(folder), {"size": SIZE, "samples": 256, "things": [], "frames": [], "threads": THREADS, **job}, 0
        self.folder.mkdir(parents=True, exist_ok=True)
        if car:
            self.job["car"] = car

    def file(self, **arrays):
        room(self.folder)
        self.count += 1
        path = self.folder / f"thing-{self.count}.npz"
        np.savez(path, **arrays)
        return str(path)

    def tubes(self, lines, colours, radius=0.25e-3, taper=6e-3, **settings):
        """Threads through (points, value) lines, thin at both ends; `colours` turns values into light."""
        points, radii = [], []
        for path, _ in lines:
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            radii.append(radius * np.clip(np.minimum(along, along[-1] - along) / taper, 0.15, 1))
            points.append(path)
        return {"kind": "tubes", **settings, "file": self.file(
            points=np.concatenate(points).astype(np.float32), radius=np.concatenate(radii).astype(np.float32),
            counts=np.array([len(p) for p in points]), colour=colours(np.concatenate([v for _, v in lines])))}

    def surface(self, kind, vertices, faces, colour, cover=None, **settings):
        arrays = dict(vertices=np.asarray(vertices, np.float32), faces=np.asarray(faces, np.int32), colour=colour)
        if cover is not None:
            arrays["cover"] = np.asarray(cover, np.float32)
        return {"kind": kind, **settings, "file": self.file(**arrays)}

    def cloud(self, density, low, cell, palette, thick, own=1.0):
        """A volume from densities of 0 to 1. Only the box that is not empty is kept, in half precision."""
        held = tuple(slice(max(f[0] - 1, 0), f[-1] + 2) if len(f := np.flatnonzero(density.any(axis=axes))) else slice(0, 1) for axes in ((1, 2), (0, 2), (0, 1)))
        return {"kind": "cloud", "material": {"stops": stops(palette), "thick": thick, "own": own},
                "file": self.file(density=density[held].astype(np.float16), low=np.asarray(low) + cell * np.array([s.start for s in held]), cell=cell)}

    def draw(self, timeout=1500):
        """Run Blender on everything that was put in, then throw away the files that were made for it."""
        room(self.folder)
        path = self.folder / "job.json"
        path.write_text(json.dumps(self.job))
        try:
            return run_script(START, Path(__file__).parent, path, timeout=timeout)
        finally:
            for made in (*self.folder.glob("thing-*"), path):
                made.unlink()


def words(size, title, note="", scales=(), corner=(0.030, 0.052), large=1.0):
    """Title, one line of facts and colour scales as an image [height, width, 4] to lay over a picture.

    A scale is (palette, low, high, name, [(value, text), ...]); several stand side by side. `large` makes the
    letters larger, for a film that is seen small.
    """
    wide, high = size
    unit = large * wide / 2400
    figure = plt.figure(figsize=(wide / 200, high / 200), dpi=200)
    figure.patch.set_alpha(0)
    left, top = corner
    figure.text(left, 1 - top, title, fontsize=21 * unit, fontweight="bold", va="top", color=INK)
    figure.text(left, 0.040, note, fontsize=9.6 * unit, va="bottom", color=QUIET)
    for k, (palette, low, highest, name, ticks) in enumerate(scales):
        start = left + 0.255 * large * k
        axis = figure.add_axes((start, 0.040 + 0.078 * large, 0.20 * large, 0.0135 * large))
        axis.imshow(np.linspace(0, 1, 512)[None], aspect="auto", cmap=palette, extent=(low, highest, 0, 1))
        axis.set_yticks([]), axis.grid(False)
        axis.set_xticks([v for v, _ in ticks], [t for _, t in ticks])
        axis.tick_params(colors=INK, labelsize=11.5 * unit, pad=5 * unit)
        for text, side in zip((axis.get_xticklabels()[0], axis.get_xticklabels()[-1]), ("left", "right")):
            text.set_horizontalalignment(side)
        for spine in axis.spines.values():
            spine.set_visible(False)
        figure.text(start, 0.040 + 0.103 * large, name, fontsize=12.5 * unit, va="bottom", color=INK)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba()).astype(np.float32) / 255
    plt.close(figure)
    return image[:high, :wide]


def lay(picture, text):
    """Words over a picture, both 0 to 1."""
    cover = text[..., 3:]
    return picture[..., :3] * (1 - cover) + text[..., :3] * cover


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255


def keep(picture, path, most=1.5e6):
    """Save as the best JPEG under `most` bytes."""
    from PIL import Image
    image = Image.fromarray((np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8))
    for quality in range(96, 60, -3):
        image.save(path, quality=quality, subsampling=0, optimize=True)
        if Path(path).stat().st_size <= most:
            break
    print(f"{path}  {Path(path).stat().st_size / 1e6:.2f} MB", flush=True)
    return path
