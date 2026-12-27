# © 2026 Ermis Tatsis. All rights reserved.
"""A three-dimensional lattice Boltzmann solver on the Apple GPU (Metal), in lattice units.

    lattice     D3Q27, cell = step = 1, sound speed 1/sqrt(3), viscosity = (tau - 1/2) / 3
    collision   cumulants, with the rates of Geier, Pasquali & Schoenherr (2017) that make diffusion
                fourth-order accurate and a limiter on the third order; the bulk rate is 1
    subgrid     Smagorinsky, solved locally from the stresses:
                tau = 1/2 [tau0 + sqrt(tau0^2 + 18 sqrt(2) Cs^2 |Pi| / rho)]
    streaming   in place, "esoteric pull" (Lehmann 2022): one copy of the 27 populations
    walls       the one-cell interpolated bounce-back of Geier et al. (2015), with the wall where
                the signed `distance` changes sign along each link, or half-way without one.
                A wall may translate and spin
    faces       periodic, slip, inlet (velocity) or outlet (density that lets plane sound out)
    force       momentum exchange: sum over wall links of c (f_out + f_back)

Without distances the walls are staircases, half a cell outside the last solid cell centre. The
kernels are in kernels.metal and are compiled when a Lattice is made.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

GHOST, SOLID = 2, 16        # cell flags; 0 and 1 are fluid away from and next to a wall
DIRECTIONS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")


@dataclass(frozen=True)
class Wall:
    """Motion of one solid part: u = velocity + rotation x (r - centre), cell centres at integers."""

    velocity: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0)
    centre: tuple = (0.0, 0.0, 0.0)


@lru_cache(maxsize=1)
def _device():
    import Metal
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        raise RuntimeError("No Metal GPU on this machine.")
    return device


@lru_cache(maxsize=2)
def _library(half):
    import Metal
    options = Metal.MTLCompileOptions.alloc().init()
    options.setFastMathEnabled_(False)      # no slower here, and rounding stays as written
    if half:
        options.setPreprocessorMacros_({"HALF_STORAGE": "1"})
    source = Path(__file__).with_name("kernels.metal").read_text()
    library, error = _device().newLibraryWithSource_options_error_(source, options, None)
    if library is None:
        raise RuntimeError(str(error))
    return library


class Lattice:
    """A box of cells. `labels` is 0 in the fluid and i + 1 in the solid that moves like walls[i].

    `distance` is the signed distance to the surface in cells, negative inside the solid. Fluid
    closer than 0.1 counts as 0.1 away: it is barely damped, and diverges beside a spinning wheel.
    Faces that are not periodic lose their outermost layer of cells to the boundary condition.
    """

    stride = 1          # steps taken at a time; more with coarser grids round this one (nested.py)

    def __init__(self, labels, viscosity, walls=(Wall(),), faces=("periodic",) * 6, inlet=(0.0, 0.0, 0.0),
                 force=(0.0, 0.0, 0.0), smagorinsky=0.0, sponge=0, sponge_viscosity=0.0, distance=None,
                 half_storage=False):
        self.labels = np.asarray(labels, np.uint8)
        self.shape, self.walls = self.labels.shape, tuple(walls)
        self.faces = dict(zip(FACES, faces))
        for axis in "xyz":
            if (self.faces[axis + "-"] == "periodic") != (self.faces[axis + "+"] == "periodic"):
                raise ValueError(f"Both {axis} faces must be periodic, or neither.")
        if self.labels.max() > len(self.walls):
            raise ValueError("Every solid label needs a wall.")
        self.half, self.time, self.viscosity, self.force = half_storage, 0, viscosity, tuple(force)
        self.params = np.array([3 * viscosity + 0.5, 18 * 2 ** 0.5 * smagorinsky ** 2, *force, *inlet,
                                self.shape[0] - 1 - sponge, max(sponge, 1), 3 * sponge_viscosity], np.float32)
        self._queue = _device().newCommandQueue()
        self._pipelines = {}

        flags = np.where(self.labels > 0, self.labels + (SOLID - 1), 0).astype(np.uint8)
        for axis, name in enumerate("xyz"):
            for end, sign in ((0, "-"), (-1, "+")):
                if self.faces[name + sign] != "periodic":
                    layer = np.moveaxis(flags, axis, 0)[end]
                    layer[layer < SOLID] = GHOST
        solid = near = self.labels > 0
        for axis in range(3):
            near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)
        flags[near & ~solid & (flags != GHOST)] = 1
        self._flags = self._buffer(flags)
        self._list_near_cells(flags)
        self._populations = self._empty(27 * flags.size * (2 if half_storage else 4))
        motion = np.array([[*w.velocity, *w.rotation, *w.centre] for w in self.walls] or [[0] * 9], np.float32)
        self._walls = self._buffer(motion)
        self.has_distance = distance is not None
        steps = np.zeros(1)
        if self.has_distance:               # in 1/64 cell
            steps = np.round(distance * 64)
            steps = np.where(solid, np.clip(steps, -127, 0), np.clip(steps, 6, 127))
        self._distance = self._buffer(steps.astype(np.int8))
        self._outlet = self._buffer(np.zeros(1, np.float32))
        self._rows = self._buffer(np.zeros((self.shape[1], 2), np.float32))
        self.populations_bytes = self._populations.length()
        self.set_state(np.zeros(3), 0.0)

    @property
    def grids(self):
        return (self,)

    @property
    def work(self):
        """Cell updates per step."""
        return float(np.prod(self.shape))

    @property
    def stepped(self):
        """Mask of the fluid cells that this grid steps itself."""
        return self._view(self._flags, np.uint8).reshape(self.shape) < GHOST

    def skip(self, cells):
        """Leave these fluid cells (a mask) out of the steps: a finer grid covers them."""
        flags = self._view(self._flags, np.uint8).reshape(self.shape)
        flags[cells & (flags < GHOST)] = GHOST
        self._list_near_cells(flags)

    def _list_near_cells(self, flags):
        near = np.flatnonzero(flags.ravel() == 1).astype(np.uint32)
        self._near_count = len(near)
        self._near = self._buffer(near if len(near) else np.zeros(1, np.uint32))
        self.fluid_cells = int((flags < GHOST).sum())

    # --- Metal plumbing -----------------------------------------------------------------------

    @staticmethod
    def _empty(length):
        return _device().newBufferWithLength_options_(int(length), 0)

    def _buffer(self, array):
        array = np.ascontiguousarray(array)
        return _device().newBufferWithBytes_length_options_(array.tobytes(), array.nbytes, 0)

    @staticmethod
    def _view(buffer, dtype):
        return np.frombuffer(buffer.contents().as_buffer(buffer.length()), dtype)

    def _pipeline(self, name, odd=False, axis=0, upper=False, outlet=False):
        key = (name, odd, axis, upper, outlet)
        if key not in self._pipelines:
            import Metal
            constants = Metal.MTLFunctionConstantValues.alloc().init()
            for index, value in enumerate((*self.shape, odd, axis, upper, outlet, self.has_distance)):
                boolean = index in (3, 5, 6, 7)
                kind = Metal.MTLDataTypeBool if boolean else Metal.MTLDataTypeUInt
                raw = np.array([value], np.bool_ if boolean else np.uint32)
                constants.setConstantValue_type_atIndex_(raw.ctypes.data, kind, index)  # pyobjc wants an address
            function, error = _library(self.half).newFunctionWithName_constantValues_error_(name, constants, None)
            if function is None:
                raise RuntimeError(str(error))
            pipeline, error = _device().newComputePipelineStateWithFunction_error_(function, None)
            if pipeline is None:
                raise RuntimeError(str(error))
            self._pipelines[key] = pipeline
        return self._pipelines[key]

    def _bind(self, encoder):
        for index, buffer in ((0, self._populations), (1, self._flags), (3, self._walls),
                              (4, self._outlet), (5, self._rows), (11, self._distance), (12, self._near)):
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        encoder.setBytes_length_atIndex_(self.params.tobytes(), self.params.nbytes, 2)

    def _commands(self, encode):
        """Run one command buffer to its end and return its GPU seconds."""
        commands = self._queue.commandBuffer()
        encoder = commands.computeCommandEncoder()
        self._bind(encoder)
        encode(encoder)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if commands.error() is not None:
            raise RuntimeError(str(commands.error()))
        return commands.GPUEndTime() - commands.GPUStartTime()

    @staticmethod
    def _dispatch(encoder, pipeline, *size):
        width = min(pipeline.maxTotalThreadsPerThreadgroup(), 256)
        group = (min(width, size[0]), 1, 1) if len(size) == 3 else (min(pipeline.threadExecutionWidth(), size[0]), 1, 1)
        encoder.setComputePipelineState_(pipeline)
        encoder.dispatchThreads_threadsPerThreadgroup_((*size, 1, 1)[:3], group)

    # --- State --------------------------------------------------------------------------------

    def set_state(self, velocity, excess=0.0):
        """Start again from equilibrium. `velocity` broadcasts to (nx, ny, nz, 3), `excess` to (nx, ny, nz)."""
        state = self._empty(16 * np.prod(self.shape))
        view = self._view(state, np.float32).reshape(*self.shape, 4)
        view[..., :3] = velocity
        view[..., 3] = excess
        view[self.labels > 0] = 0
        self.time = 0

        def encode(encoder):
            encoder.setBuffer_offset_atIndex_(state, 0, 8)
            self._dispatch(encoder, self._pipeline("initialise"), *self.shape[::-1])
        self._commands(encode)

    def observe(self, box=None):
        """(velocity [..., 3], density excess) of the cells in box = (x0, y0, z0, x1, y1, z1)."""
        low, high = (box[:3], box[3:]) if box is not None else ((0, 0, 0), self.shape)
        size = [int(b - a) for a, b in zip(low, high)]
        out = self._empty(16 * np.prod(size))
        corner = np.array([*low, 0], np.uint32)

        def encode(encoder):
            encoder.setBytes_length_atIndex_(corner.tobytes(), corner.nbytes, 9)
            encoder.setBuffer_offset_atIndex_(out, 0, 10)
            self._dispatch(encoder, self._pipeline("observe", odd=self.time % 2 == 0), *size[::-1])
        self._commands(encode)
        field = self._view(out, np.float32).reshape(*size, 4).copy()    # the view does not keep `out` alive
        return field[..., :3], field[..., 3]

    # --- Time stepping ------------------------------------------------------------------------

    @cached_property
    def _faces(self):
        order = []
        for axis, name in enumerate("xyz"):         # x first, so that edges mirror finished ghosts
            across = [n for i, n in enumerate(self.shape[::-1]) if i != 2 - axis]
            for upper, sign in enumerate("-+"):
                kind = self.faces[name + sign]
                if kind in ("inlet", "outlet"):
                    order.append(("open_face", axis, bool(upper), kind == "outlet", across))
                elif kind == "slip":
                    order.append(("slip_face", axis, bool(upper), False, across))
                elif kind not in ("periodic", "wall", "seam"):
                    raise ValueError(f"Unknown face {kind!r}.")
        return order

    def _encode_stride(self, encoder, links):
        self._encode_step(encoder, links)

    def _encode_step(self, encoder, links):
        odd = self.time % 2 == 1
        self._dispatch(encoder, self._pipeline("step", odd=odd), *self.shape[::-1])
        if self._near_count:
            self._dispatch(encoder, self._pipeline("step_near", odd=odd), self._near_count)
        if self.faces["x+"] == "outlet":
            self._dispatch(encoder, self._pipeline("outlet_rows", odd=odd), self.shape[1])
            self._dispatch(encoder, self._pipeline("outlet_mean", odd=odd), 1)
        for name, axis, upper, outlet, across in self._faces:
            self._dispatch(encoder, self._pipeline(name, odd, axis, upper, outlet), *across)
        if links:
            self._dispatch(encoder, self._pipeline("wall_links", odd=odd), links)
        self.time += 1

    def run(self, steps, sample=50, on=(), about=(0.0, 0.0, 0.0), busy=0.15):
        """Advance, and return (force, moment, GPU seconds) on the solids with labels `on`.

        Forces are averages over each `sample` steps with shape (samples, len(on), 3), moments are
        about the point `about`. Pressure counts from the resting density, so where a part touches
        another solid that patch carries ambient pressure. `busy` bounds one command buffer (s),
        so that the screen stays responsive. `steps` and `sample` are multiples of `stride`.
        """
        if steps % self.stride or sample % self.stride:
            raise ValueError(f"Take steps and samples in multiples of {self.stride}.")
        force, moment, seconds, batch = [], [], 0.0, 1
        links = self._links(tuple(on)) if len(on) else None
        self._load = 0.0
        done = 0
        while done < steps:
            target = min(sample, steps - done)
            if links:
                self._view(links["total"], np.float32)[:] = 0
            todo = target // self.stride
            while todo:
                count = min(batch, todo)

                def encode(encoder):
                    if links:
                        encoder.setBuffer_offset_atIndex_(links["where"], 0, 6)
                        encoder.setBuffer_offset_atIndex_(links["total"], 0, 7)
                    for _ in range(count):
                        self._encode_stride(encoder, links["count"] if links else 0)
                spent = self._commands(encode)
                seconds += spent
                todo -= count
                batch = max(1, min(4 * batch, int(busy * count / max(spent, 1e-6))))
            done += target
            if links:
                push = links["c"] * (self._view(links["total"], np.float32).astype(float) / target)[:, None]
                twist = np.cross(links["middle"] - np.asarray(about), push)
                force.append([push[p].sum(0) for p in links["part"]])
                moment.append([twist[p].sum(0) for p in links["part"]])
                self._load = self._load + push * (target / steps)
        return np.array(force), np.array(moment), seconds

    # --- Forces -------------------------------------------------------------------------------

    def surface_load(self):
        """(points [n, 3] in cells, force [n, 3]) on the solids of the last run, averaged over it."""
        return self._link_cache[1]["middle"], self._load

    def _links(self, on):
        if getattr(self, "_link_cache", (None,))[0] != on:
            self._link_cache = (on, self._find_links(on))
        return self._link_cache[1]

    def _find_links(self, on):
        """Every (fluid cell, direction) whose next cell belongs to one of the labels."""
        flags = self._view(self._flags, np.uint8).reshape(self.shape)
        body = np.isin(self.labels, on)
        if not body.any():
            raise ValueError("No solid cell has the labels asked for.")
        where = np.argwhere(body)
        low, high = where.min(0), where.max(0) + 1
        cells, directions = [], []
        for q, c in enumerate(DIRECTIONS):
            if q == 13:
                continue
            solid = np.argwhere(body[tuple(slice(a, b) for a, b in zip(low, high))]) + low
            fluid = (solid - c) % self.shape
            fluid = fluid[flags[tuple(fluid.T)] <= 1]
            cells.append(fluid)
            directions.append(np.full(len(fluid), q))
        cells, directions = np.concatenate(cells), np.concatenate(directions)
        c = DIRECTIONS[directions]
        target = (cells + c) % self.shape
        labels = self.labels[tuple(target.T)]
        held = np.ravel_multi_index(np.where((directions > 13)[:, None], target, cells).T, self.shape)
        where = np.stack([held, directions], axis=1)
        return {"count": len(cells), "where": self._buffer(where.astype(np.uint32)),
                "total": self._buffer(np.zeros(len(cells), np.float32)), "c": c, "middle": cells + 0.5 * c,
                "part": [labels == label for label in on]}
