# © 2026 Ermis Tatsis. All rights reserved.
"""The studio: a dark floor, soft lamps, the car, and what the data becomes. Runs inside Blender.

It is told what to draw by a JSON job and .npz files with everything in metres, and draws in centimetres,
because rays that start on a surface need room for their rounding. It knows nothing of aerodynamics.

    job     size, samples, exposure, floor, lamps, car, things, frames
    car     mesh (.npz: vertices, faces, part), paints (one per part), moves (m, one per part)
    thing   kind (tubes, solid, veil, sheet, cloud), file (.npz), and settings of its material
    frame   out (.png), camera (eye, target, lens, fstop, focus), things that only this frame has, values (.npy)
"""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

import materials

CM = 100.0
SHARP = 0.50            # rad between two faces that meet in an edge and not in a curve
LAMPS = {               # place and target in m, width and depth in m, radiance, whether the floor gets it too
    "studio": (((0.10, 0.10, 0.60), (0.07, 0.0, 0.0), 1.10, 0.34, 5.0, True), ((0.15, 0.95, 0.34), (0.07, 0.0, 0.02), 1.50, 0.22, 7.0, False),
               ((-0.95, 0.30, 0.42), (0.0, 0.0, 0.02), 0.60, 0.30, 4.0, False), ((-0.10, -0.95, 0.55), (0.07, 0.0, 0.02), 1.30, 0.45, 2.4, False),
               ((1.10, -0.35, 0.50), (0.12, 0.0, 0.02), 0.90, 0.35, 3.0, False)),
    "under": (((0.05, 0.10, -0.70), (0.07, 0.0, 0.0), 1.10, 0.40, 2.6, True), ((0.10, -0.80, -0.25), (0.07, 0.0, 0.0), 1.20, 0.20, 3.4, True),
              ((-0.80, 0.10, -0.25), (0.0, 0.0, 0.0), 0.50, 0.20, 3.0, True), ((0.05, 0.70, 0.10), (0.07, 0.0, 0.0), 1.0, 0.20, 3.0, True)),
}
SKY = ((0.0, 0.010), (0.45, 0.035), (0.62, 0.16), (1.0, 0.42))      # height (0 below, 0.5 level, 1 above) and brightness in what the paint mirrors
BACKDROP = (0.0165, 0.0170, 0.0185)


def mesh(name, vertices, faces, smooth=True, sharp=None):
    """An object from corners in metres and faces of three or four corners."""
    made = bpy.data.meshes.new(name)
    made.vertices.add(len(vertices)), made.loops.add(faces.size), made.polygons.add(len(faces))
    made.vertices.foreach_set("co", (np.asarray(vertices, float) * CM).astype(np.float32).ravel())
    made.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    made.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))
    made.update(calc_edges=True)
    if smooth:
        made.shade_smooth()
        if sharp:
            made.set_sharp_from_angle(angle=sharp)
    held = bpy.data.objects.new(name, made)
    bpy.context.collection.objects.link(held)
    return held


def give(held, name, values):
    """A value for each corner, one number or a colour in linear light."""
    values = np.asarray(values, np.float32)
    if values.ndim == 1:
        held.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", values)
    else:
        full = np.ones((len(values), 4), np.float32)
        full[:, :values.shape[1]] = values
        held.data.attributes.new(name, "FLOAT_COLOR", "POINT").data.foreach_set("color", full.ravel())


def tubes(data, thing):
    """Round threads through lists of points, with a colour and a radius for each point."""
    made = bpy.data.hair_curves.new("tubes")
    made.add_curves([int(n) for n in data["counts"]])
    made.attributes["position"].data.foreach_set("vector", (data["points"] * CM).astype(np.float32).ravel())
    radius = made.attributes.get("radius") or made.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", (data["radius"] * CM).astype(np.float32))
    held = bpy.data.objects.new("tubes", made)
    bpy.context.collection.objects.link(held)
    give(held, "colour", data["colour"])
    made.materials.append(materials.matte(own=thing.get("own", 0.45), roughness=0.3))
    return held


def surface(data, thing):
    held = mesh(thing["kind"], data["vertices"], data["faces"], smooth=thing["kind"] != "sheet", sharp=thing.get("sharp"))
    give(held, "colour", data["colour"])
    if thing["kind"] == "sheet":
        give(held, "cover", data["cover"])
        held.visible_shadow = False
    made = {"solid": materials.matte, "veil": materials.veil, "sheet": materials.sheet}[thing["kind"]]
    held.data.materials.append(made(**thing.get("material", {})))
    return held


def cloud(data, thing):
    """A grid of densities, handed to Blender through an OpenVDB file."""
    import openvdb
    grid = openvdb.FloatGrid()
    grid.copyFromArray(data["density"].astype(np.float32), tolerance=1e-4)
    grid.name, grid.gridClass = "density", openvdb.GridClass.FOG_VOLUME
    grid.transform = openvdb.createLinearTransform(voxelSize=float(data["cell"]) * CM)
    path = str(Path(thing["file"]).with_suffix(".vdb"))
    openvdb.write(path, grids=[grid])
    made = bpy.data.volumes.new("cloud")
    made.filepath = path
    held = bpy.data.objects.new("cloud", made)
    held.location = Vector((data["low"] + data["cell"] / 2) * CM)
    bpy.context.collection.objects.link(held)
    made.materials.append(materials.cloud(**thing["material"]))
    return held


def build(thing):
    with np.load(thing["file"]) as data:
        held = {"tubes": tubes, "cloud": cloud}.get(thing["kind"], surface)(data, thing)
    held.visible_diffuse = False            # what the data gives off may be mirrored, but lights nothing
    return held


def car(job):
    """The car in its paint, or in the colours of its data."""
    with np.load(job["mesh"]) as data:
        vertices, faces, part = data["vertices"].astype(float), data["faces"], data["part"]
        colour = data["colour"] if "colour" in data else None
    if job.get("moves"):
        of = np.zeros(len(vertices), int)
        of[faces.ravel()] = np.repeat(part, 3)
        vertices = vertices + np.array(job["moves"])[of]
    if job.get("hidden"):
        faces, part = (a[~np.isin(part, job["hidden"])] for a in (faces, part))
    held = mesh("car", vertices, faces, sharp=SHARP)
    if colour is not None:
        give(held, "colour", colour)
    paints = sorted(set(job["paints"]))
    for paint in paints:
        held.data.materials.append(materials.PAINTS[paint]() if paint in materials.PAINTS else materials.matte())
    held.data.polygons.foreach_set("material_index", np.array([paints.index(p) for p in job["paints"]], np.int32)[part])
    return held


def aim(held, place, target):
    held.location = Vector(place) * CM
    held.rotation_euler = (Vector(target) - Vector(place)).to_track_quat("-Z", "Y").to_euler()


def studio(job, things):
    """Lamps, floor and a faint sky that the paint can mirror."""
    scene = bpy.context.scene
    lit = bpy.data.collections.new("lit")           # what the lamps behind the car shine on: in the floor they would only be glare
    for held in things:
        lit.objects.link(held)
    for place, target, wide, deep, radiance, all_of_it in LAMPS[job.get("lamps", "studio")]:
        lamp = bpy.data.lights.new("lamp", "AREA")
        lamp.shape, lamp.size, lamp.size_y = "RECTANGLE", wide * CM, deep * CM
        lamp.energy = job.get("light", 1.0) * radiance * np.pi * wide * deep * CM ** 2
        held = bpy.data.objects.new("lamp", lamp)
        aim(held, place, target)
        held.visible_camera = False
        if not all_of_it:
            held.light_linking.receiver_collection = lit
        scene.collection.objects.link(held)
    scene.world = materials.sky([(h, job.get("light", 1.0) * b) for h, b in SKY], job.get("backdrop", BACKDROP))
    if job.get("floor", True):
        size = 6.0
        ground = mesh("floor", np.array([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)]), np.array([[0, 1, 2, 3]]), smooth=False)
        ground.data.materials.append(materials.floor(centre=(0.07 * CM, 0, 0), near=0.30 * CM, far=1.5 * CM))


def camera(job):
    scene = bpy.context.scene
    lens = bpy.data.cameras.new("camera")
    lens.lens, lens.clip_end = job.get("lens", 70.0), 1e5
    lens.shift_x, lens.shift_y = job.get("shift", (0, 0))
    if job.get("fstop"):
        lens.dof.use_dof, lens.dof.aperture_fstop = True, job["fstop"]
        lens.dof.focus_distance = (Vector(job.get("focus", job["target"])) - Vector(job["eye"])).length * CM
    held = bpy.data.objects.new("camera", lens)
    aim(held, job["eye"], job["target"])
    scene.collection.objects.link(held)
    scene.camera = held
    return held


def pictures(setting, kind):
    """PNG for a still that words are laid over, a small JPEG for a frame of a film."""
    setting.file_format, setting.color_mode, setting.color_depth, setting.quality = kind, "RGB", "8", 95


def prepare(job):
    scene = bpy.context.scene
    for held in list(bpy.data.objects):
        bpy.data.objects.remove(held)
    scene.render.engine = "CYCLES"
    chosen = bpy.context.preferences.addons["cycles"].preferences
    chosen.compute_device_type = "METAL"
    chosen.get_devices()
    for device in chosen.devices:
        device.use = device.type == "METAL"
    cycles, fast = scene.cycles, job.get("device", "GPU") == "GPU"
    cycles.device, cycles.samples = "GPU" if fast else "CPU", job["samples"]
    cycles.use_adaptive_sampling, cycles.adaptive_threshold = True, job.get("noise", 0.015)
    cycles.use_denoising, cycles.denoiser, cycles.denoising_use_gpu = True, "OPENIMAGEDENOISE", fast
    cycles.max_bounces, cycles.transparent_max_bounces, cycles.sample_clamp_indirect = 8, 48, 6.0
    cycles.volume_biased, cycles.volume_step_rate = job.get("biased", True), job.get("volume_step", 1.0)
    render = scene.render
    if job.get("threads"):
        render.threads_mode, render.threads = "FIXED", job["threads"]
    render.resolution_x, render.resolution_y = job["size"]
    render.resolution_percentage = 100
    render.use_persistent_data = True
    pictures(render.image_settings, job.get("format", "PNG"))
    scene.cycles_curves.shape, scene.cycles_curves.subdivisions = "THICK", 3
    scene.view_settings.view_transform = job.get("view", "Standard")
    scene.view_settings.exposure = job.get("exposure", 0.0)


def values(out, held):
    """The car's attribute `value` at every pixel, as an array [height, width, 4] with the first row at the top."""
    scene, kept = bpy.context.scene, list(held.data.materials)
    hidden = [o for o in scene.collection.all_objects if o is not held and o.type != "CAMERA"]
    was = [o.hide_render for o in hidden]
    render, view, cycles = scene.render, scene.view_settings, scene.cycles
    before = view.view_transform, cycles.samples, cycles.use_denoising, render.film_transparent, cycles.pixel_filter_type
    for o in hidden:
        o.hide_render = True
    for k in range(len(kept)):
        held.data.materials[k] = materials.bare("value")
    view.view_transform, cycles.samples, cycles.use_denoising, render.film_transparent, cycles.pixel_filter_type = "Raw", 1, False, True, "BOX"
    setting, was_format = render.image_settings, render.image_settings.file_format
    setting.file_format, setting.color_mode, setting.color_depth = "OPEN_EXR", "RGBA", "32"
    path = str(Path(out).with_suffix(".exr"))
    render.filepath = path
    bpy.ops.render.render(write_still=True)
    picture = bpy.data.images.load(path)
    picture.colorspace_settings.name = "Non-Color"
    wide, high = picture.size
    pixels = np.empty(wide * high * 4, np.float32)
    picture.pixels.foreach_get(pixels)
    np.save(out, pixels.reshape(high, wide, 4)[::-1])
    bpy.data.images.remove(picture)
    Path(path).unlink()
    pictures(setting, was_format)
    view.view_transform, cycles.samples, cycles.use_denoising, render.film_transparent, cycles.pixel_filter_type = before
    for o, w in zip(hidden, was):
        o.hide_render = w
    for k, material in enumerate(kept):
        held.data.materials[k] = material


def run(path):
    job = json.loads(Path(path).read_text())
    prepare(job)
    body = car(job["car"]) if job.get("car") else None
    studio(job, [body] * bool(body) + [build(thing) for thing in job.get("things", ())])
    for frame in job["frames"]:
        own = [camera(frame["camera"])] + [build(t) for t in frame.get("things", ())]
        for held in own[1:]:
            bpy.data.collections["lit"].objects.link(held)
        bpy.context.scene.render.filepath = frame["out"]
        bpy.ops.render.render(write_still=True)
        if frame.get("values"):
            with np.load(job["car"]["mesh"]) as data:
                give(body, "value", data["value"])
            values(frame["values"], body)
        for thing in frame.get("things", ()):           # read once and not needed again
            for made in Path(thing["file"]).parent.glob(Path(thing["file"]).stem + ".*"):
                made.unlink()
        for held in own:
            data = held.data
            bpy.data.objects.remove(held)
            if data.users == 0:
                bpy.data.batch_remove([data])
        print("drawn", frame["out"], flush=True)


run(sys.argv[sys.argv.index("--") + 2])
