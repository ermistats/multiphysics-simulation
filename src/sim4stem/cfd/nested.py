# © 2026 Ermis Tatsis. All rights reserved.
"""Finer grids inside a coarse one, so that small cells are spent only near the car.

    each inner grid     half the cell and half the time step of the grid round it: the same
                        lattice velocity and speed of sound, viscosity and strain rates rescaled
    overlap             the inner grid's two outermost layers are filled from the outer grid, and
                        one ring of outer cells inside it is filled from the inner grid. Two inner
                        steps use up the two layers, so nothing is interpolated in time
    interpolation       compact and quadratic (Kutscher, Geier & Krafczyk 2018): velocities at the
                        eight corners of a cube plus differences of the strain rates that the
                        stresses carry; density and third-order cumulants trilinear. Higher
                        cumulants restart from zero

The grids are staggered: a coarse cell centre is the middle of eight fine cells, and the two
layers of fine cells at a seam lie a quarter of a coarse cell either side of a coarse corner.
"""

import numpy as np

from .lattice import Lattice, Wall
from .tunnel import AIR_VISCOSITY, WindTunnel


class NestedLattice(Lattice):
    """A Lattice inside `outer` (a Lattice or a NestedLattice), which it covers and drives.

    `corner` places it: along an axis with a seam or a wall, its first two layers of cells lie either
    side of the corner number `corner[axis]` of the outer grid (corner k is the low side of cell k).
    An axis that is periodic in both grids is covered in full. Faces are "seam", "wall" or
    "periodic"; a "wall" face must sit on the outer grid's own wall, whose layer is cell 0 or n - 1.
    Steps, forces and `observe` are those of this grid; `stride` of its steps are one of the outermost.
    """

    def __init__(self, labels, outer, corner, walls, faces, distance=None):
        super().__init__(labels, 2 * outer.viscosity, walls, faces, force=tuple(f / 2 for f in outer.force),
                         distance=distance, half_storage=outer.half)
        if outer.params[1]:
            raise ValueError("Nested grids run without the Smagorinsky model.")
        self.outer, self.stride = outer, 2 * outer.stride
        periodic = np.array([self.faces[name + "-"] == "periodic" for name in "xyz"])
        # Centre of cell i in the outer grid's coordinates: origin + (i + 1/2) / 2.
        self.origin = np.where(periodic, 0.0, np.asarray(corner) - 0.5)
        self._couple()

    @property
    def grids(self):
        """Every grid, outermost first."""
        return (*self.outer.grids, self)

    @property
    def work(self):
        """Cell updates per step of this grid, all grids together."""
        return super().work + self.outer.work / 2

    # --- Seams --------------------------------------------------------------------------------

    def _couple(self):
        outer, shape, ends = self.outer, np.array(self.shape), []
        low, high = np.zeros(3, int), np.array(outer.shape)     # outer cells that this grid covers
        for axis, name in enumerate("xyz"):
            kinds = self.faces[name + "-"], self.faces[name + "+"]
            if kinds[0] == "periodic":
                if shape[axis] != 2 * outer.shape[axis]:
                    raise ValueError(f"A periodic {name} axis needs twice the outer grid's cells.")
            else:
                if shape[axis] % 2:
                    raise ValueError(f"The {name} axis needs an even number of cells.")
                first, last = int(self.origin[axis] + 0.5), int(self.origin[axis] - 0.5 + shape[axis] / 2)
                low[axis] = first + (kinds[0] == "seam")
                high[axis] = last - (kinds[1] == "seam")
                if first - 2 * (kinds[0] == "seam") < 1 or last + 2 * (kinds[1] == "seam") > outer.shape[axis] - 1:
                    raise ValueError(f"The inner grid is too close to the outer grid's {name} faces.")
            ends.append(kinds)
        ring = np.zeros(outer.shape, bool)
        covered = np.zeros(outer.shape, bool)
        inside = tuple(slice(a, b) for a, b in zip(low, high))
        covered[inside] = True
        shell = np.zeros(self.shape, bool)
        for axis, kinds in enumerate(ends):
            for kind, coarse, fine in ((kinds[0], low[axis], slice(0, 2)), (kinds[1], high[axis] - 1, slice(-2, None))):
                if kind == "seam":
                    np.moveaxis(ring, axis, 0)[coarse] |= np.moveaxis(covered, axis, 0)[coarse]
                    np.moveaxis(shell, axis, 0)[fine] = True
        if (outer.labels[covered] > 0).any() or (self.labels[shell] > 0).any() and not self._only_walls(shell):
            raise ValueError("A seam may not cut through a solid, nor cover one of the outer grid.")
        outer.skip(covered)

        fine = np.argwhere(shell & (self.labels == 0))
        centre = self.origin + (fine + 0.5) / 2
        middle = np.rint(centre).astype(int)                    # the corner between the 8 outer cells
        for axis, kinds in enumerate(ends):
            if kinds[0] == "wall":                              # no cube reaches into the wall ...
                middle[:, axis] = np.maximum(middle[:, axis], 2)
            if kinds[1] == "wall":                              # ... so there the polynomial extrapolates
                middle[:, axis] = np.minimum(middle[:, axis], outer.shape[axis] - 2)
        self._refill = self._seam(outer, self, middle - 1, fine, centre - middle, 0.5)
        coarse = np.argwhere(ring)
        first = np.rint(2 * (coarse - self.origin)).astype(int)
        self._return = self._seam(self, outer, first, coarse, np.zeros((len(coarse), 3)), 2.0)

    def _only_walls(self, shell):
        """Whether the solids in the shell all belong to the layers of "wall" faces."""
        solid = (self.labels > 0) & shell
        for axis, name in enumerate("xyz"):
            for sign, layer in (("-", 0), ("+", -1)):
                if self.faces[name + sign] == "wall":
                    np.moveaxis(solid, axis, 0)[layer] = False
        return not solid.any()

    @staticmethod
    def _seam(source, target, first, cells, offset, scale):
        """Buffers for filling `cells` of the target from the cubes whose lowest corner is `first`."""
        cube = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        corners = (first[:, None] + cube) % source.shape
        index = np.ravel_multi_index(np.moveaxis(corners, 2, 0), source.shape)
        unique, notes = np.unique(index, return_inverse=True)
        if source.labels.ravel()[unique].any():
            raise ValueError("A solid is too close to a seam.")
        seams = np.zeros(len(cells), [("target", np.uint32), ("notes", np.uint32, 8), ("offset", np.float32, 3)])
        seams["target"] = np.ravel_multi_index(cells.T, target.shape)
        seams["notes"], seams["offset"] = notes.reshape(index.shape), offset
        return {"source": source, "target": target, "read": (source._buffer(unique.astype(np.uint32)), len(unique)),
                "write": (source._buffer(seams), len(seams)), "notes": source._empty(68 * len(unique)),
                "scale": np.float32(scale).tobytes()}

    @staticmethod
    def _encode_seam(encoder, seam):
        for grid, name, (buffer, count) in ((seam["source"], "seam_read", seam["read"]),
                                            (seam["target"], "seam_write", seam["write"])):
            grid._bind(encoder)
            encoder.setBuffer_offset_atIndex_(buffer, 0, 14)
            encoder.setBuffer_offset_atIndex_(seam["notes"], 0, 15)
            encoder.setBytes_length_atIndex_(seam["scale"], 4, 16)
            grid._dispatch(encoder, grid._pipeline(name, odd=grid.time % 2 == 0), count)

    # --- Time stepping ------------------------------------------------------------------------

    def _encode_stride(self, encoder, links):
        grids = self.grids

        def advance(level):
            grid = grids[level]
            grid._bind(encoder)
            grid._encode_step(encoder, links if grid is self else 0)
            if grid is not self:
                inner = grids[level + 1]
                advance(level + 1)
                advance(level + 1)
                self._encode_seam(encoder, inner._return)
                self._encode_seam(encoder, inner._refill)
        advance(0)


class NestedTunnel(WindTunnel):
    """A WindTunnel whose body sits in the finest of several nested grids.

    `solid`, `cell` and `coarsen` describe the finest grid, as in WindTunnel; each grid round it has
    cells twice as large. `wraps` gives, from the finest grid outwards, the space (ahead, behind,
    side, above) between the body and the edge of each inner grid in body lengths; `margins` does
    the same for the tunnel. Below a body without a road the space above is used. `lattice` is the
    finest grid, so `on`, `corner`, forces and `lattice.observe` are in its cells, and
    `lattice.grids` holds them all, outermost first. Another `seed` gives another disturbance of the first
    instant, and so another sample of the same wake.
    """

    def __init__(self, solid, cell, coarsen=1, speed=20.0, density=1.2, viscosity=AIR_VISCOSITY, wheels=(), road=True,
                 moving_road=True, reynolds=None, wraps=((0.08, 0.35, 0.1, 0.1), (0.25, 0.9, 0.3, 0.3)),
                 margins=(0.8, 1.7, 0.6, 0.75), lattice_speed=0.1, half_storage=False, yaw_deg=None, jet=None,
                 still=False, seed=0):
        solid, near = self._read(solid, cell, coarsen, speed, density, viscosity, road, reynolds, lattice_speed, wheels)
        wind, sides = self._turn(yaw_deg, still)
        rolling = wind if road and moving_road else (0.0, 0.0, 0.0)
        size, length = np.array(solid.shape), self.length_cells
        depth = len(wraps)

        # Work outwards: shape of each grid and, in its cells, the low corner of the body.
        shapes, corners, seats, low = [], [], [], None
        for level, (ahead, behind, side, above) in enumerate((*wraps, margins)):
            scale = 2.0 ** -level
            before = np.array([ahead, side, above]) * length * scale
            after = np.array([behind, side, above]) * length * scale
            ghosts = 2 if level < depth else 1
            corner = np.ceil(before) + ghosts
            if road:
                corner[2] = 1
            if level:                                       # seat the finer grid on a corner of this one
                seat = np.maximum(np.rint(corner - corners[-1] / 2 + 0.5), 4)
                if road:
                    seat[2] = 1
                corner = seat - 0.5 + corners[-1] / 2
                seats.append(seat.astype(int))
            shape = np.ceil(corner + size * scale + after).astype(int) + ghosts
            if level:
                shape = np.maximum(shape, seats[-1] + shapes[-1] // 2 + 3)
            if level < depth:
                shape += shape % 2
            shapes.append(shape)
            corners.append(corner)
        self.corner = corners[0].astype(int)
        self.corners = corners[::-1]                        # of the body in each grid, outermost first

        tunnel = tuple(int(n) for n in shapes[-1])
        self.blockage = self.frontal_area / ((tunnel[1] - 2) * (tunnel[2] - 2) * (self.cell * 2 ** depth) ** 2)
        sponge = int(margins[1] * length / 2 ** depth) // 4
        if tunnel[0] - 1 - sponge < seats[-1][0] + shapes[-2][0] / 2 + 2:
            raise ValueError("The inner grids reach into the sponge before the outlet.")
        ground = (Wall(velocity=rolling),) if road else ()

        def empty(shape):
            labels = np.zeros(shape, np.uint8)
            if road:
                labels[:, :, 0] = 1
            return labels

        faces = ("inlet", "outlet", sides, sides, "wall" if road else "slip", "slip")
        grid = Lattice(empty(tunnel), self.lattice_viscosity / 2 ** depth, ground, faces, inlet=wind,
                       sponge=sponge, sponge_viscosity=0.02, half_storage=half_storage)
        seams = ("seam",) * 4 + ("wall" if road else "seam", "seam")
        for shape, seat in zip(shapes[-2:0:-1], seats[:0:-1]):
            grid = NestedLattice(empty(shape), grid, seat, ground, seams)
        labels, distance, walls = self._fill(tuple(int(n) for n in shapes[0]), solid, near, wheels, road, rolling, jet)
        self.lattice = NestedLattice(labels, grid, seats[0], walls, seams, distance)
        random = np.random.default_rng(seed)
        for grid in self.lattice.grids:                     # 1 % of noise, as in WindTunnel
            noise = random.random((*grid.shape, 3), np.float32)
            noise -= 0.5
            noise *= 0.02 * lattice_speed
            noise += np.array(wind, np.float32)
            grid.set_state(noise)
