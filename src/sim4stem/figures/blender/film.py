# © 2026 Ermis Tatsis. All rights reserved.
"""The unsteady wake in slow motion: one instant of the simulation per frame, none made up in between.

Drawing a frame takes several seconds, so the frames stay in the scratch folder and a run goes on where the
last one stopped. The film is put together when the last frame is there.
"""

from pathlib import Path
import subprocess

import numpy as np

from . import data, studio
from .pictures import LOSS_SCALE, THICK, thickness

SIZE, RATE = (1920, 1080), 24
WAY = (((-0.29, -0.39, 0.200), (0.105, 0.0, 0.004), 46.0), ((0.13, -0.60, 0.215), (0.165, 0.0, 0.006), 44.0))      # eye, target and lens at the start and the end
BATCH = 12              # frames in one run of Blender


def view(share):
    """The camera after this share of the film: a slow swing round the car that starts and ends at rest."""
    s = share * share * (3 - 2 * share)
    (eye, target, lens), (eye1, target1, lens1) = ([np.asarray(v, float) for v in end] for end in WAY)
    target = (1 - s) * target + s * target1
    turn = [np.arctan2(*(e - t)[1::-1]) for e, t in ((eye, WAY[0][1]), (eye1, WAY[1][1]))]
    reach = [np.hypot(*(e - t)[:2]) for e, t in ((eye, WAY[0][1]), (eye1, WAY[1][1]))]
    angle, far = (1 - s) * turn[0] + s * turn[1], (1 - s) * reach[0] + s * reach[1]
    height = (1 - s) * eye[2] + s * eye1[2]
    return {"eye": (float(target[0] + far * np.cos(angle)), float(target[1] + far * np.sin(angle)), float(height)),
            "target": [float(v) for v in target], "lens": float((1 - s) * lens + s * lens1)}


def cloud_of(path, solid):
    """(density 0 to 1, corner of the box, cell) of one instant: the loss of total pressure, without the faint rest of clean air."""
    with np.load(path) as held:
        low, cell = np.asarray(held["low"], float), float(held["cell"])
        if "loss" in held:
            loss = data.unpack(held["loss"].astype(np.float32))
        else:
            loss = data.Box(held["velocity"].astype(np.float32), held["pressure"].astype(np.float32), solid, low, cell).loss
    return thickness(loss, solid), low, cell


def film(case, folder, most=None, samples=96):
    """Draw up to `most` missing frames; with all of them there, write car-film.mp4 and car-film.gif."""
    paths, solid = data.instants(case.folder, case.tag), data.only(case.folder, case.tag, "solid")
    if not paths:
        raise FileNotFoundError(f"No instants in {case.folder}/film_{case.tag}.")
    kept = case.scratch / f"film-{case.tag}"
    kept.mkdir(exist_ok=True)
    frames = [kept / f"{k:04d}.jpg" for k in range(len(paths))]
    missing = [k for k, frame in enumerate(frames) if not frame.exists()][:most]
    for start in range(0, len(missing), BATCH):
        stand = studio.Set(case.scratch / "film-set", case.painted, size=SIZE, samples=samples, noise=0.03, format="JPEG", device=case.device)
        for k in missing[start:start + BATCH]:
            density, low, cell = cloud_of(paths[k], solid)
            stand.job["frames"].append({"out": str(frames[k]), "camera": view(k / max(len(paths) - 1, 1)),
                                        "things": [stand.cloud(density, low, cell, LOSS_SCALE[0], thick=THICK)]})
        stand.draw()
        print(f"frames {missing[start]} to {missing[min(start + BATCH, len(missing)) - 1]} of {len(paths)}", flush=True)
    if all(frame.exists() for frame in frames):
        write(case, frames, Path(folder))


def slowness(case):
    """How many times slower than life the film runs."""
    with np.load(data.instants(case.folder, case.tag)[0]) as held:
        apart = float(held["apart"]) if "apart" in held else 0.0
    return 1 / (RATE * apart) if apart else 0.0


def write(case, frames, folder):
    slow = slowness(case)
    note = case.facts("Loss of total pressure, instant by instant" + (f", {slow:,.0f} times slower than life" if slow else ""))
    text = studio.words(SIZE, "The wake in slow motion", note, [LOSS_SCALE])
    film, short = folder / "car-film.mp4", folder / "car-film.gif"
    for rate in (20, 22, 24, 26, 28):
        pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(RATE), "-i", "-",
                                 "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", str(rate), str(film)], stdin=subprocess.PIPE)
        for frame in frames:
            picture = studio.lay(studio.load(frame), text)
            pipe.stdin.write((np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("ffmpeg could not write the film.")
        if film.stat().st_size < 12e6:
            break
    for wide in (800, 720, 640, 560):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(max(0.0, len(frames) / RATE / 2 - 1.5)), "-t", "3", "-i", str(film), "-vf",
                        f"fps=12,scale={wide}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(short)], check=True)
        if short.stat().st_size < 6e6:
            break
    print(f"{film}  {film.stat().st_size / 1e6:.1f} MB, {short}  {short.stat().st_size / 1e6:.1f} MB", flush=True)
