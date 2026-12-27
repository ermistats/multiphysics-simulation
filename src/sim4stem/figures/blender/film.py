# © 2026 Ermis Tatsis. All rights reserved.
"""The unsteady wake in slow motion: one instant of the simulation per frame, none made up in between.

Drawing a frame takes several seconds, so the frames stay in the scratch folder and a run goes on where the
last one stopped. The film and its poster are put together when the last frame is there.
"""

from pathlib import Path
import subprocess
import time

import numpy as np

from . import data, studio
from .pictures import LOSS_SCALE, THICK, thickness

SIZE, RATE = (1280, 720), 24
WAY = (((-0.29, -0.39, 0.200), (0.105, 0.0, 0.004), 46.0), ((0.13, -0.60, 0.215), (0.165, 0.0, 0.006), 44.0))      # eye, target and lens at the start and the end
BATCH = 24              # frames in one run of Blender
MOST, SHORT = 15e6, 5e6 # bytes of the film and of its preview
STEP = 2.0              # cells that a ray goes through the cloud at a time: at this size no eye tells it from 1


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


def drawn(frame):
    """Whether a frame is there and whole: a run that is stopped may leave half a file."""
    try:
        return bool(studio.load(frame).size)
    except (OSError, SyntaxError):
        return False


def film(case, folder, most=None, size=SIZE, samples=16, instants=None, so_far=False):
    """Draw up to `most` missing frames of the first `instants`; with all of them there, write car-film.mp4, its poster car-film.jpg and the preview car-film.gif.

    `so_far` draws nothing and puts together the frames up to the first missing one.
    """
    paths, solid = data.instants(case.folder, case.tag)[:instants], data.only(case.folder, case.tag, "solid")
    if not paths:
        raise FileNotFoundError(f"No instants in {case.folder}/film_{case.tag}.")
    kept = case.scratch / f"film-{case.tag}-{size[0]}"
    kept.mkdir(exist_ok=True)
    frames = [kept / f"{k:04d}.jpg" for k in range(len(paths))]
    missing = [k for k, frame in enumerate(frames) if not drawn(frame)]
    if so_far:
        return write(case, frames[:missing[0]] if missing else frames, Path(folder), size)
    missing = missing[:most]
    for start in range(0, len(missing), BATCH):
        batch, began = missing[start:start + BATCH], time.time()
        stand = studio.Set(case.scratch / "film-set", case.painted, size=size, samples=samples, noise=0.03, volume_step=STEP, format="JPEG", device=case.device)
        for k in batch:
            density, low, cell = cloud_of(paths[k], solid)
            stand.job["frames"].append({"out": str(frames[k]), "camera": view(k / max(len(paths) - 1, 1)),
                                        "things": [stand.cloud(density, low, cell, LOSS_SCALE[0], thick=THICK)]})
        stand.draw()
        print(f"frames {batch[0]} to {batch[-1]} of {len(paths)}: {(time.time() - began) / len(batch):.1f} s each", flush=True)
    if all(drawn(frame) for frame in frames):
        write(case, frames, Path(folder), size)


def slowness(case):
    """How many times slower than life the film runs."""
    with np.load(data.instants(case.folder, case.tag)[0]) as held:
        apart = float(held["apart"]) if "apart" in held else 0.0
    return 1 / (RATE * apart) if apart else 0.0


def behind(case):
    """How far the instants reach behind the car, m. There the wake is cut off; it does not end."""
    with np.load(data.instants(case.folder, case.tag)[0]) as held:
        return float(held["low"][0] + held["cell"] * held["loss" if "loss" in held else "pressure"].shape[0] - case.car.vertices[:, 0].max())


def write(case, frames, folder, size):
    slow = slowness(case)
    note = case.facts((f"{slow:,.0f} times slower than life" if slow else "Instant by instant") + f"; the data ends {100 * behind(case):.0f} cm behind the car", ground="")
    text = studio.words(size, "The wake in slow motion", note, [LOSS_SCALE], large=1.4)
    film = folder / "car-film.mp4"
    for rate in (14, 16, 18, 20, 22, 24, 26, 28):
        pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(RATE), "-i", "-",
                                 "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", str(rate), str(film)], stdin=subprocess.PIPE)
        for frame in frames:
            picture = studio.lay(studio.load(frame), text)
            pipe.stdin.write((np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("ffmpeg could not write the film.")
        if film.stat().st_size < MOST:
            break
    print(f"{film}  {film.stat().st_size / 1e6:.1f} MB, {len(frames) / RATE:.1f} s", flush=True)
    studio.keep(studio.lay(studio.load(frames[len(frames) // 2]), text), folder / "car-film.jpg")
    preview(film, folder / "car-film.gif", len(frames) / RATE)


def preview(film, path, seconds):
    """A silent loop for pages that do not play a film: from its middle, as long and as wide as SHORT allows."""
    for long, wide in ((5, 800), (5, 720), (4, 720), (4, 640), (4, 560), (3, 560), (3, 480)):
        long = min(long, seconds)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{(seconds - long) / 2:.3f}", "-t", f"{long:.3f}", "-i", str(film), "-vf",
                        f"fps=12,scale={wide}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
                        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", str(path)], check=True)
        if path.stat().st_size < SHORT:
            break
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB, {long:g} s, {wide} px", flush=True)
