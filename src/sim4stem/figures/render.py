# © 2026 Ermis Tatsis. All rights reserved.
"""A ray tracer on the GPU for a car and the air around it (kernel: render.metal).

Every pixel is computed from the simulated fields: nothing is drawn by hand or smoothed for looks,
apart from rounding the voxel steps of the car's surface over 0.4 mm.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

SKY, ROAD = (0.010, 0.014, 0.022), (0.030, 0.036, 0.046)
PAINT = ((0.62, 0.65, 0.70, 0.25), (0.035, 0.038, 0.045, 0.30), (0.55, 0.42, 0.16, 0.55), (0.62, 0.65, 0.70, 0.25))


def ramp(*hexes):
    """A 256-step colour map (linear light) through these colours."""
    stops = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes])
    at = np.linspace(0, len(stops) - 1, 256)
    srgb = np.column_stack([np.interp(at, np.arange(len(stops)), stops[:, k]) for k in range(3)])
    return np.column_stack([srgb ** 2.2, np.ones(256)]).astype(np.float32)


SPEED = ramp("#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e8f3ff")                    # still to fast, one hue
PRESSURE = ramp("#1757ac", "#338ced", "#9dc8f7", "#c9cbd0", "#f3a9a0", "#eb6263", "#b52a2c")    # suction, none, push


@dataclass
class Shell:
    """The car for the renderer: signed distance in metres, and which part each cell belongs to."""

    distance: np.ndarray
    part: np.ndarray            # 0 body, 1 wheels, 2 cartridge
    low: np.ndarray
    cell: float


def shell(geometry, cell=0.25e-3, rim=8, smooth=1.6):
    """The renderer's car. Coordinates start at the corner of `geometry.flow_grid`: x from the nose, z from the road.

    `smooth` rounds the voxel steps, in cells: walls thinner than about twice that vanish.
    """
    voxels, wheels = geometry.flow_grid(cell)
    bare = geometry.flow_grid(cell, cartridge=False)[0].solid
    solid = np.pad(voxels.solid, ((rim, rim), (rim, rim), (rim, rim)))
    part = np.zeros(solid.shape, np.uint8)
    extra = voxels.solid.copy()
    extra[:bare.shape[0]] &= ~bare
    part[rim:-rim, rim:-rim, rim:-rim][extra] = 2
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5 - rim) * cell for n in solid.shape], indexing="ij", sparse=True)
    for w in wheels:
        part[((x - w["x"]) ** 2 + (z - w["z"]) ** 2 < (w["radius"] + 2 * cell) ** 2) & (np.abs(y - w["y"]) < w["width"] / 2 + 2 * cell)] = 1
    return of_cells(solid, part, np.full(3, -rim * cell), cell, smooth)


def of_cells(solid, part, low, cell, smooth=1.6):
    """A Shell from solid cells and the part each belongs to."""
    signed = (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)
    return Shell(gaussian_filter(signed, smooth) * cell, part, np.asarray(low, float), cell)


@lru_cache(maxsize=1)
def _pipeline():
    import Metal
    from ..cfd.lattice import _device
    source = Path(__file__).with_name("render.metal").read_text()
    library, error = _device().newLibraryWithSource_options_error_(source, None, None)
    if library is None:
        raise RuntimeError(str(error))
    pipeline, error = _device().newComputePipelineStateWithFunction_error_(library.newFunctionWithName_("draw"), None)
    if pipeline is None:
        raise RuntimeError(str(error))
    return pipeline


def texture(*channels):
    """A 3D half-float texture from 1, 2 or 4 arrays [x, y, z]."""
    import Metal
    from ..cfd.lattice import _device
    form = {1: Metal.MTLPixelFormatR16Float, 2: Metal.MTLPixelFormatRG16Float, 4: Metal.MTLPixelFormatRGBA16Float}[len(channels)]
    data = np.stack([np.asarray(c).transpose(2, 1, 0) for c in channels], axis=-1).astype(np.float16)
    depth, height, width, count = data.shape
    kind = Metal.MTLTextureDescriptor.alloc().init()
    kind.setTextureType_(Metal.MTLTextureType3D)
    kind.setPixelFormat_(form)
    kind.setWidth_(width), kind.setHeight_(height), kind.setDepth_(depth)
    made = _device().newTextureWithDescriptor_(kind)
    made.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage_(
        Metal.MTLRegionMake3D(0, 0, 0, width, height, depth), 0, 0, data.tobytes(), 2 * count * width, 2 * count * width * height)
    return made


def camera(eye, target, angle_deg=30.0):
    forward = np.subtract(target, eye).astype(float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    return np.asarray(eye, float), forward, right, np.cross(right, forward), np.tan(np.radians(angle_deg) / 2)


def draw(car, air, low, cell, view, size=(1600, 900), iso=0.0, opacity=0.6, haze=0.0, by_pressure=False,
         by_drag=False, speed_range=(0.0, 1.2), pressure_range=(-1.0, 1.0), light=(-0.45, -0.55, 0.85), step=0.5, supersample=2,
         air_map=SPEED, paint=None):
    """An RGB image. `car` is (texture, Shell), `air` a texture of (Q, colour, pressure, haze) whose corner is at `low` (m).

    `paint` is a colour (linear light) and shine for each part, in place of PAINT.
    """
    from ..cfd.lattice import _device
    eye, forward, right, up, half = view
    wide, high = (n * supersample for n in size)
    skin, shape = car[1], np.array([air.width(), air.height(), air.depth()])
    light = np.asarray(light) / np.linalg.norm(light)
    scene = np.array([[*eye, half], [*forward, wide / high], [*right, iso], [*up, opacity], [*light, step],
                      [*low, cell], [*(np.asarray(low) + shape * cell), haze],
                      [*skin.low, skin.cell], [*(skin.low + np.array(skin.distance.shape) * skin.cell), 2.0 if by_drag else float(by_pressure)],
                      [*speed_range, *pressure_range]], np.float32).tobytes() + np.array([wide, high, 0, 0], np.uint32).tobytes()
    paint = np.array([*(PAINT if paint is None else paint), (*SKY, 0), (*ROAD, 0)], np.float32)
    out = _device().newBufferWithLength_options_(16 * wide * high, 0)
    commands = _device().newCommandQueue().commandBuffer()
    encoder = commands.computeCommandEncoder()
    encoder.setComputePipelineState_(_pipeline())
    encoder.setTexture_atIndex_(air, 0)
    encoder.setTexture_atIndex_(car[0], 1)
    for index, data in enumerate((scene, air_map.tobytes(), PRESSURE.tobytes(), paint.tobytes())):
        held = _device().newBufferWithBytes_length_options_(data, len(data), 0)
        encoder.setBuffer_offset_atIndex_(held, 0, index)
    encoder.setBuffer_offset_atIndex_(out, 0, 4)
    encoder.dispatchThreads_threadsPerThreadgroup_((wide, high, 1), (16, 16, 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    if commands.error() is not None:
        raise RuntimeError(str(commands.error()))
    image = np.frombuffer(out.contents().as_buffer(out.length()), np.float32).reshape(high, wide, 4)[..., :3]
    return image.reshape(size[1], supersample, size[0], supersample, 3).mean(axis=(1, 3))
