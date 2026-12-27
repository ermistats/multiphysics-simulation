# © 2026 Ermis Tatsis. All rights reserved.
"""A wind tunnel whose cells exist only where they are needed, down to a thin shell on the car's own surface.

    blocks      8 x 8 x 8 cells, each block with a list of its 26 neighbours. Every level halves the cell and the
                time step. A level is any set of blocks: the finest is a shell round the surface, and each
                coarser one wraps it. Blocks inside solids, or covered by finer ones, do not exist
    seams       those of nested.py without the boxes. Blocks begin at an odd cell, so that everywhere two fine
                cells lie either side of a corner of the coarse grid. Such a cluster of 2 x 2 x 2 fine cells
                is filled from the 8 coarse cells round its corner if any cluster beside it is missing, and a
                coarse cell is filled from its 8 fine ones if none of its 8 clusters is of that kind. That loses
                mass and momentum where a wake crosses, so what crosses each coarse face is counted on both grids
                and the coarse cell beside it is given the difference (not beside a body's walls, not quite at the road)
    walls       stand where the triangles cut the links (surface.py), also between two cells of air
    turbulence  none is modelled: the limiter of the cumulant collision takes out what the cells cannot hold
                (implicit large eddies), and y+ says where the layer at the wall is resolved. It does not speak of a
                layer that has left the wall: that needs a cell or more to its half-thickness (cfd-sparse.md)
    statistics  means and products of velocity and pressure in every cell, and pressure and friction at every
                cell on a wall, are added up on the GPU as it steps

SparseLattice works in lattice units, SparseTunnel in metres round a surface.Body. The kernels are in sparse.metal.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags_array, hstack
from scipy.spatial import cKDTree

from . import surface
from .lattice import DIRECTIONS, FACES, GHOST, SOLID, _device
from .surface import ROAD
from .tunnel import AIR_VISCOSITY

EDGE, CELLS = 8, 512
NONE = 0xFFFFFFFF
EIGHTH = 1 << 16        # the eighths of a wall cell whose force another grid counts are kept above its part
FIELDS = 11             # density excess, velocity, and the products ee, uu, vv, ww, uv, uw, vw
CONSTANTS = {"odd": 3, "axis": 4, "upper": 5, "outlet": 6, "tally": 8, "weigh": 9, "sponge": 10, "single": 11, "calm": 12, "yield": 13, "walled": 14}
CUBE = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
AROUND = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
WAYS = [(a, b, i, j, 1.0 if not (a or b) else 0.5 if not (a and b) else 1 / 3 if i == j else 1 / 6)
        for a in (-1, 0, 1) for b in (-1, 0, 1) for i in range(2 if a else 1) for j in range(2 if b else 1)]       # through a face of a seam: see sparse.metal
WALL_FACE = np.dtype([(n, np.uint32) for n in ("inside", "way", "real", "account")])
FILL = np.dtype([("cell", np.uint32), ("seat", np.uint32), ("fill", np.float32, 4), ("fixed", np.float32, 4)])
WALLED = np.dtype([("inside", np.int64), ("way", int), ("real", np.uint32), ("depth", int), ("paid", np.int64), ("body", bool), ("still", float, 4), ("moving", float, 4)])
PATCH = np.dtype([("notes", np.uint32, 8), ("target", np.uint32, 8), ("near", np.uint32, 8), ("offset", np.float32, 3)])
RECEIVER = np.dtype([("cell", np.uint32), ("first", np.uint32), ("count", np.uint32), ("cut", np.uint32), ("solve", np.float32, 10)])
SPREAD = 6              # rounds of averaging between neighbours of what is owed at a wall: some two and a half coarse cells
BATCH = 16_384          # blocks at a time where they are unfolded on the processor


@lru_cache(maxsize=2)
def _library(half):
    import Metal
    options = Metal.MTLCompileOptions.alloc().init()
    options.setFastMathEnabled_(False)
    if half:
        options.setPreprocessorMacros_({"HALF_STORAGE": "1"})
    source = "\n".join(Path(__file__).with_name(name).read_text() for name in ("kernels.metal", "sparse.metal"))
    library, error = _device().newLibraryWithSource_options_error_(source, options, None)
    if library is None:
        raise RuntimeError(str(error))
    return library


def _buffer(array):
    array = np.ascontiguousarray(array)
    buffer = _zeros(array.nbytes, np.uint8)
    _view(buffer, np.uint8)[:array.nbytes] = array.reshape(-1).view(np.uint8)
    return buffer


def _zeros(count, dtype=np.float32):
    buffer = _device().newBufferWithLength_options_(int(max(count, 36)) * np.dtype(dtype).itemsize, 0)
    if buffer is None:
        raise MemoryError("The GPU has no room for this grid.")
    return buffer


def _view(buffer, dtype=np.float32):
    return np.frombuffer(buffer.contents().as_buffer(buffer.length()), dtype)


def _even(c, excess, u):
    """Equilibrium of the population along c, less its weight, for air with one density excess and velocities (n, 3): as in kernels.metal."""
    a = 1.5 * u * u
    g = np.where(np.asarray(c) == 0, -a, 3 * np.asarray(c) * u + 2 * a)
    return np.array([2 / 3, 1 / 6])[np.abs(c)].prod() * ((1 + excess) * np.prod(1 + g, axis=1) - 1)


def _shares(cut):
    """For cells whose links `cut` (a bit each) end in walls: how to turn momentum (3) and mass that are due into what each free link
    gets, as the upper half of a matrix, and whether the free links are enough for that."""
    masks, seat = np.unique(cut, return_inverse=True)
    free = (masks[:, None] >> np.arange(27, dtype=np.uint32) & 1) == 0
    weight = np.array([2 / 3, 1 / 6])[np.abs(DIRECTIONS)].prod(axis=1)
    ways = np.column_stack([DIRECTIONS, np.ones(27)])
    sums = np.einsum("nq,qi,qj->nij", free * weight, ways, ways)
    good = np.linalg.eigvalsh(sums)[:, 0] > 0.03
    solve = np.linalg.inv(np.where(good[:, None, None], sums, np.eye(4)))
    return solve[(slice(None), *np.triu_indices(4))][seat], good[seat]


def _shifted(mask, axis, by, periodic, road, beyond=False):
    """mask[i + by] along an axis. Outside the box is `beyond`, but for periodic axes and what lies under a road."""
    out = np.roll(mask, -by, axis)
    if not periodic[axis]:
        ends = np.moveaxis(out, axis, 0)
        if by > 0:
            ends[-by:] = beyond
        elif road and axis == 2:
            ends[:-by] = np.moveaxis(mask, axis, 0)[:1]
        else:
            ends[:-by] = beyond
    return out


@dataclass
class Region:
    """Blocks of one level: block (i, j, k) of `mask` is block base + (i, j, k) of the level."""

    base: np.ndarray
    mask: np.ndarray


class Level:
    """The blocks of one cell size: their cells, walls and populations."""

    def __init__(self, depth, region, viscosity, cut=None):
        self.depth, self.region, self.viscosity, self.cut, self.time, self.clusters = depth, region, viscosity, cut, 0, None
        self.edges, self.owners = np.zeros(1, int), np.zeros(0, int)

    @property
    def count(self):
        return len(self.blocks)

    def locate(self, cells):
        """Index of the cells (n, 3) in the arrays of the GPU, or -1 where there is none."""
        cells = np.asarray(cells)
        wrapped = np.where(self.period > 0, (cells + 1) % np.maximum(self.period, 1), cells + 1)
        block = (wrapped >> 3) - self.region.base
        exists = ((block >= 0) & (block < self.region.mask.shape)).all(axis=1)
        block = np.where(exists[:, None], block, 0)
        found = self.place[block[:, 0], block[:, 1], block[:, 2]]
        within = wrapped & 7
        return np.where(exists & (found >= 0), found.astype(np.int64) * CELLS + (within[:, 0] * 8 + within[:, 1]) * 8 + within[:, 2], -1)

    def cells(self, index):
        """The cells (n, 3) with these indices."""
        within = index % CELLS
        return self.blocks[index // CELLS] * EDGE - 1 + np.stack([within // 64, within // 8 % 8, within % 8], axis=-1)


class SparseLattice:
    """Grids of blocks inside each other, in the lattice units of the coarsest.

    `blocks` is the size of the coarsest grid, which fills the box from cell -1 on; `regions[k]` holds the blocks
    of level k + 1, each inside the one before. `cuts` gives the walls on the levels that a body touches, and
    `motions` (velocity, rotation, centre) for each part: cells per step, radians per step, and coarsest cells
    counted so that cell a lies between a and a + 1. `road` is the velocity of a wall under cell 0, or None.
    `repay` is the share of what the seams lost in mass and momentum that is given back in each step: 0 only measures it
    and None does not even count. With `soft` the inlet gives way to sound that runs into it, where a fixed speed would throw it back.
    `calm` is the width, in coarsest cells, of a strip along each of the six faces that swallows sound (0 for none): it
    pulls the air back to its own average over the last 2000 steps. That still slowed the wind ahead of a car by 0.13 % and
    pushes on the air from outside, so no balance of momentum holds with it: prefer `soft`.
    """

    def __init__(self, blocks, viscosity, faces=("periodic",) * 6, regions=(), cuts=None, motions=(), road=None,
                 inlet=(0.0, 0.0, 0.0), force=(0.0, 0.0, 0.0), sponge=0, sponge_viscosity=0.0, half_storage=False, calm=None, soft=False, repay=1.0):
        self.faces, self.half, self.road = dict(zip(FACES, faces)), half_storage, road
        self.periodic = np.array([self.faces[a + "-"] == "periodic" for a in "xyz"])
        self.viscosity, self.force, self.inlet = viscosity, np.array(force, float), tuple(inlet)
        self.queue, self._pipelines = _device().newCommandQueue(), {}
        cuts = cuts or {}
        whole = Region(np.zeros(3, int), np.ones(blocks, bool))
        self.levels = [Level(k, region, viscosity * 2 ** k, cuts.get(k)) for k, region in enumerate((whole, *regions))]
        self.soft, self.repay = soft, repay
        self.sponge = (8 * blocks[0] - 2 - sponge, max(sponge, 1), 3 * sponge_viscosity)
        self.motions = list(motions) or [((0, 0, 0), (0, 0, 0), (0, 0, 0))]
        for level in self.levels:
            level.period = np.where(self.periodic, np.array(blocks) * EDGE * 2 ** level.depth, 0)
        for level, child in zip(self.levels, (*self.levels[1:], None)):
            self._lay_out(level, child)
            level.cut = None                                # as large as the grid itself, and on the GPU by now
        self.cramped = 0                                # places of the seams that could not be interpolated
        for outer, inner in zip(self.levels, self.levels[1:]):
            self._join(outer, inner)
        self._find_faces()
        self._calm = self._strips(calm) if calm is not None and max(calm) > 0 else None
        self.stride = 2 ** (len(self.levels) - 1)       # steps of the finest grid in one of the coarsest
        self._schedule = self._plan()
        self._stirred = None
        self.reset()
        self.set_state(lambda x: (np.zeros((len(x), 3)), 0.0))

    # --- Layout -------------------------------------------------------------------------------

    def _lay_out(self, level, child):
        """Decide which blocks exist and what each of their cells is; make the lists for the GPU."""
        wide, held = (self.periodic, self.road is not None), level.region.mask
        covered, start = self._covered(child) if child else (np.zeros((1, 1, 1), bool), np.zeros(3, int))
        candidates = np.argwhere(held)
        kept, flags = [], []
        ring = np.pad(held, 1)
        for axis in range(3):                           # the rim of the mask, beyond the box
            ends = np.moveaxis(ring, axis, 0)
            if self.periodic[axis]:
                ends[0], ends[-1] = ends[-2], ends[1]
            elif level.depth == 0:
                ends[0], ends[-1] = True, True
            elif wide[1] and axis == 2 and level.region.base[2] == 0:
                ends[0] = ends[1]
        unfold = np.array([0] + [1] * EDGE + [2])
        for some in np.array_split(candidates, len(candidates) // BATCH + 1):
            low = (some + level.region.base) * EDGE - 2             # first cell of the block with a rim of one
            solid = self._gather(level.cut.solid, low - level.cut.low, level.period) if level.cut else np.zeros((len(some), 10, 10, 10), bool)
            if wide[1]:
                solid |= (low[:, 2, None] + np.arange(10) < 0)[:, None, None]
            hidden = self._gather(covered, low - start, level.period)
            open_ = ~solid & ~hidden
            use = open_.any(axis=(1, 2, 3))
            some, low, solid, hidden = some[use], low[use], solid[use], hidden[use]
            beside = np.stack([ring[tuple((some + 1 + c).T)] for c in AROUND], axis=1).reshape(-1, 3, 3, 3)
            gone = ~beside[:, unfold][:, :, unfold][:, :, :, unfold]
            for axis in (1, 2, 3):
                part = [np.take(gone, range(a, a + EDGE), axis) for a in (0, 1, 2)]
                gone = part[0] | part[1] | part[2]
            core = (slice(None),) + (slice(1, -1),) * 3
            own = np.zeros((len(some), 8, 8, 8), np.uint8)
            own[hidden[core] | gone] = GHOST
            own[solid[core]] = SOLID
            kept.append(some + level.region.base)
            flags.append(own.reshape(-1, CELLS))
        level.blocks = np.concatenate(kept).astype(np.int32)
        flags = np.concatenate(flags + [np.full((1, CELLS), GHOST, np.uint8)])      # the last block is the spare
        level.place = np.full(held.shape, -1, np.int32)
        level.place[tuple((level.blocks - level.region.base).T)] = np.arange(level.count)
        if level.depth == 0:
            self._mark_faces(level, flags)
        beside = np.full((level.count + 1, 27), level.count, np.uint32)
        for k, c in enumerate(AROUND):
            found = level.locate((level.blocks + c) * EDGE - 1)
            beside[:-1, k] = np.where(found >= 0, found // CELLS, level.count)
        level.beside, level.corner = _buffer(beside), _buffer(np.pad(level.blocks * EDGE - 1, ((0, 1), (0, 1))).astype(np.int32))
        self._list_walls(level, flags)
        level.flags = _buffer(flags)
        level.populations = _zeros((level.count + 1) * CELLS * 27, np.float16 if self.half else np.float32)
        level.params = np.array([3 * level.viscosity + 0.5, 0.0, *(self.force / 2 ** level.depth), *self.inlet,
                                 self.sponge[0], self.sponge[1], self.sponge[2]], np.float32)
        level.fluid_cells = int((flags < GHOST).sum())
        level.usable = (flags < GHOST).ravel()          # may feed a seam: neither solid nor refilled itself
        level.usable_air = level.usable.copy()          # may be looked at

    @staticmethod
    def _gather(dense, low, period):
        """dense[low : low + 10] for many corners; False outside, and round the corner on periodic axes."""
        shape = np.array(dense.shape)
        index = low[:, None, :] + np.arange(10)[None, :, None]
        index = np.where(period > 0, index % np.maximum(period, 1), index)
        good = (index >= 0) & (index < shape)
        index = np.where(good, index, 0)
        out = dense[index[:, :, None, None, 0], index[:, None, :, None, 1], index[:, None, None, :, 2]]
        out &= good[:, :, None, None, 0] & good[:, None, :, None, 1] & good[:, None, None, :, 2]
        return out

    def _clusters(self, child):
        """(clusters of the child whose 26 neighbours all exist or hold no air, clusters of its rim, clusters without any air, corner of the first).

        A grid may end inside a body. If the clusters missing there made a rim, air that the child steps by itself would count as the
        parent's as well: a sheet between the seam and the wall that is paid for what crosses and that nobody asks for its pressure.
        """
        if child.clusters is None:                      # the first call comes while the child's walls are still at hand
            inside, road = child.region.mask, self.road is not None and child.region.base[2] == 0
            for axis in range(3):
                inside = np.repeat(inside, EDGE // 2, axis)
            solid = np.zeros(inside.shape, bool)
            if child.cut is not None:                   # cluster k holds the cells 2 k - 1 and 2 k, and so does pair k of the cut's own box
                full, shape = child.cut.solid, np.array(child.cut.solid.shape) // 2
                for axis in range(3):
                    full = np.moveaxis(full, axis, 0)
                    full = np.moveaxis(full[0:2 * shape[axis]:2] & full[1:2 * shape[axis]:2], 0, axis)
                first = child.region.base * (EDGE // 2) - (child.cut.low + 1) // 2
                here = tuple(slice(max(-f, 0), max(min(m, n - f), 0)) for f, m, n in zip(first, solid.shape, shape))
                there = tuple(slice(h.start + f, h.stop + f) for h, f in zip(here, first))
                if all(h.stop > h.start for h in here):
                    solid[here] = full[there]
            deep = inside | solid
            for axis in range(3):
                deep = deep & _shifted(deep, axis, 1, self.periodic, road) & _shifted(deep, axis, -1, self.periodic, road)
            deep &= inside
            child.clusters = deep, inside & ~deep, solid, child.region.base * (EDGE // 2)
        return child.clusters

    def _covered(self, child):
        """(cells of the parent whose air the child steps by itself: their 8 clusters are deep inside it or hold no air; the cell of the first)."""
        deep, _, solid, low = self._clusters(child)
        deep = deep | solid
        for axis in range(3):
            if self.periodic[axis]:
                deep = deep & np.roll(deep, -1, axis)
            else:                                       # cells low - 1 to low + n - 1
                pad = [(0, 0)] * 3
                pad[axis] = (1, 1)
                wide = np.moveaxis(np.pad(deep, pad), axis, 0)
                if axis == 2 and self.road is not None and low[2] == 0:
                    wide[0] = wide[1]
                deep = np.moveaxis(wide[:-1] & wide[1:], 0, axis)
        return deep, low - np.where(self.periodic, 0, 1)

    def _mark_faces(self, level, flags):
        """The outermost layer of cells at each open face belongs to the boundary condition."""
        cells = flags[:-1].reshape(-1, 8, 8, 8)
        for axis, name in enumerate("xyz"):
            last = level.region.mask.shape[axis] - 1
            for sign, at, layer in (("-", 0, 0), ("+", last, 7)):
                if self.faces[name + sign] in ("periodic", "road"):
                    continue
                own = np.flatnonzero(level.blocks[:, axis] == at)
                part = np.moveaxis(cells, axis + 1, 1)
                part[own, layer] = np.where(part[own, layer] >= SOLID, part[own, layer], GHOST)

    def _list_walls(self, level, flags):
        """The cells whose links a wall cuts, ordered by part, and those links."""
        rows, skins = [], []
        if level.cut is not None:
            cut = level.cut
            index = level.locate(cut.cells + cut.low)
            on = np.repeat(index >= 0, np.diff(cut.first))
            own = np.repeat(index, np.diff(cut.first))
            rows.append((own[on], cut.q[on], cut.share[on], cut.part[on], cut.normal[on]))
            here = index >= 0
            skins.append((index[here], cut.towards[here], cut.distance[here], cut.owner[here], cut.thin[here]))
        if self.road is not None:
            low = np.flatnonzero(level.blocks[:, 2] == 0)
            across = np.arange(64) * 8 + 1
            index = (low[:, None] * CELLS + across).ravel().astype(np.int64)
            index = index[flags.ravel()[index] < SOLID]
            down = np.flatnonzero(DIRECTIONS[:, 2] == -1)
            n = len(index) * len(down)
            rows.append((np.repeat(index, len(down)), np.tile(down, len(index)).astype(np.uint8), np.full(n, 0.5, np.float32),
                         np.full(n, ROAD, np.int16), np.tile(np.array([0, 0, 1], np.float32), (n, 1))))
            index = index[~np.isin(index, skins[0][0])] if skins else index
            skins.append((index, np.tile(np.array([0, 0, 1], np.float32), (len(index), 1)), np.full(len(index), 0.5, np.float32),
                          np.full(len(index), ROAD, np.int16), np.zeros(len(index), bool)))
        if not rows:
            rows, skins = [(np.zeros(0, np.int64),) + (np.zeros(0),) * 3 + (np.zeros((0, 3)),)], [(np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int), np.zeros(0, bool))]
        index, q, share, part, normal = (np.concatenate(p) for p in zip(*rows))
        where, towards, distance, owner, thin = (np.concatenate(p) for p in zip(*skins))
        order = np.lexsort((where, owner))
        where, towards, distance, owner, thin = where[order], towards[order], distance[order], owner[order], thin[order]
        rank = np.empty(len(where), np.int64)
        rank[np.argsort(where)] = np.arange(len(where))
        sort = np.argsort(where)
        seat = sort[np.searchsorted(where[sort], index)] if len(where) else index
        order = np.lexsort((share, q, seat))                        # the nearest wall of each link
        fresh = np.ones(len(order), bool)
        fresh[1:] = (np.diff(seat[order]) != 0) | (np.diff(q[order].astype(int)) != 0)
        order = order[fresh]
        seat, q, share, part, normal = seat[order], q[order].astype(np.int64), share[order], part[order], normal[order]
        near = np.zeros(len(where), [("cell", np.uint32), ("cut", np.uint32), ("first", np.uint32), ("part", np.uint32)])
        near["cell"], near["part"] = where, owner
        near["cut"] = np.bincount(seat, 2.0 ** q, len(where)).astype(np.uint32)
        near["first"] = np.concatenate([[0], np.cumsum(np.bincount(seat, minlength=len(where)))])[:-1]
        flat = flags.ravel()
        flat[where[flat[where] == 0]] = 1
        level.near, level.near_count = _buffer(near), len(near)
        beside = level.locate(level.cells(where[seat]) + DIRECTIONS[q]) if len(q) else np.zeros(0, int)                # -1 for no block, which is no solid
        level.links = _buffer(_packed(share, part, normal, flags.ravel()[beside] < SOLID))
        level.gone = _zeros(len(share))
        level.skins = _buffer(np.concatenate([towards, distance[:, None]], axis=1).astype(np.float32))
        level.wall_index, level.wall_part, level.wall_thin = where, owner, thin
        level.wall_foot = level.cells(where) + 0.5 - distance[:, None] * towards if len(where) else np.zeros((0, 3))
        level.wall_normal, level.wall_distance = towards.astype(np.float32), distance.astype(np.float32)
        level.wall_sort = sort
        level.touches = bool((owner != ROAD).any()) if len(owner) else False
        # Area of wall that each cell answers for: a wall with the normal n meets |c.n| links along c per unit of area,
        # and the sum of w (c.n)^2 over the half of them that point at it is 1/6.
        weight = np.array([2 / 3, 1 / 6])[np.abs(DIRECTIONS)].prod(axis=1)
        meets = np.abs((normal * DIRECTIONS[q]).sum(axis=1)) if len(q) else np.zeros(0)
        level.wall_area = np.bincount(seat, 6 * weight[q] * meets * (part != ROAD), len(where)).astype(np.float32)
        level.airs, level.load = _zeros(4 * len(near)), _zeros(6 * len(near))
        walls = np.zeros((64, 9), np.float32)
        scale = 2.0 ** level.depth
        for k, (velocity, rotation, centre) in enumerate(self.motions):
            walls[k] = [*velocity, *(np.array(rotation) / scale), *(np.array(centre) * scale - 0.5)]
        if self.road is not None:
            walls[ROAD, :3] = self.road
        level.walls = _buffer(walls)
        chunks = []
        for number in np.unique(owner):
            first, last = np.searchsorted(owner, [number, number + 1])
            starts = np.arange(first, last, 2048)
            chunks += [(number, s, min(2048, last - s)) for s in starts]
        level.owners = np.array([c[0] for c in chunks], int)
        level.chunks = _buffer(np.array([c[1:] for c in chunks], np.uint32))
        level.sums = _zeros(9 * len(chunks))

    # --- Seams --------------------------------------------------------------------------------

    def _join(self, outer, inner):
        _, rim, _, low = self._clusters(inner)
        corners = np.argwhere(rim) + low                            # corner k lies between the cells k - 1 and k
        targets = inner.locate((2 * corners[:, None] + CUBE - 1).reshape(-1, 3)).reshape(-1, 8)
        solid = np.append(_view(inner.flags, np.uint8), SOLID)
        targets = np.where(solid[targets] >= SOLID, -1, targets)
        used = (targets >= 0).any(axis=1)
        corners, targets = corners[used], targets[used]
        for held in (inner.usable, inner.usable_air):               # stale until it is refilled; the outer grid has air there
            held[targets[targets >= 0]] = False
        self._share_walls(outer, inner)
        grids = [self._links_of(level) for level in (outer, inner)]
        inner.refill = self._seam(outer, inner, corners - 1, targets, grids[1])

        covered, start = self._covered(inner)
        cells = np.argwhere(self._beside_open(covered, start)) + start
        index = outer.locate(cells)
        flags = np.append(_view(outer.flags, np.uint8), SOLID)
        good = (index >= 0) & (flags[index] < SOLID)
        cells, index = cells[good], index[good]
        patches = np.full((len(cells), 8), -1, np.int64)
        patches[:, 0] = index
        inner.give = self._seam(inner, outer, 2 * cells, patches, grids[1])
        outer.usable[index] = True
        inner.faces = self._seam_faces(grids, covered, start)

    def _seam_faces(self, grids, covered, start):
        """Accounts of what crosses the coarse faces between covered cells and those that the outer grid steps itself.

        `table` holds the faces without a wall near them, one account each, which is paid to the cell beyond. Near a wall every
        face of either grid has its own account (`fine`, `coarse`), because a thin wall may stand between them, and each is
        paid to a cell on its own side. `fills` keeps still air still there, see sparse.metal.
        """
        (outer, *_), (inner, *_) = grids
        around = np.array([(0, b, c) for b in (-1, 0, 1) for c in (-1, 0, 1)])
        corner = np.array([(0, b, c) for b in (0, 1) for c in (0, 1)])
        ring = np.argwhere(self._beside_open(covered, start)) + start
        plain, walled = [], []
        for way in range(6):
            axis, sign = way % 3, 1 if way < 3 else -1
            e, turn = np.eye(3, dtype=int)[axis] * sign, (np.arange(3) + axis) % 3
            aside, four = np.empty_like(around), np.empty_like(corner)
            aside[:, turn] = around
            four[:, turn] = corner + [int(sign > 0), 0, 0]
            inside = ring[~self._holds(covered, start, ring + e)]
            fine, both = 2 * inside[:, None] + four, np.stack([aside, aside + e])
            at = outer.locate((inside[:, None, None] + both).reshape(-1, 3)), inner.locate((fine[:, :, None, None] + both).reshape(-1, 3))
            free = np.ones(len(inside), bool)
            for (level, air, cut), index, near in zip(grids, at, (18, 72)):
                free &= (air[index] & (cut[index] == 0)).reshape(len(inside), near).all(axis=1)
            rows = np.column_stack([outer.locate(inside), np.full(len(inside), way), inner.locate(fine.reshape(-1, 3)).reshape(-1, 4)])
            plain.append((rows[free], outer.locate(inside[free] + e)))
            for k in (0, 1):
                cells = fine[~free].reshape(-1, 3) if k else inside[~free]
                beyond = np.repeat(inside[~free] + e, 4 if k else 1, axis=0)
                if len(cells):
                    walled.append(self._walled_faces(grids, k, covered, start, cells, beyond, way, turn))
        table = np.concatenate([p[0] for p in plain]).astype(np.uint32)
        walled = np.concatenate(walled) if walled else np.zeros(0, WALLED)
        unpaid, walled = int((walled["paid"] < 0).sum()), walled[walled["paid"] >= 0]
        walled = walled[np.argsort(walled["depth"], kind="stable")]
        # At a wall the cell that is paid adds what the open links of its accounts would lack in even air.
        cells, seat = np.unique(walled["paid"], return_inverse=True)
        even = np.zeros((2, len(cells), 4))
        for held, name in zip(even, ("still", "moving")):
            np.add.at(held, seat, walled[name] * np.where(walled["depth"] == 0, -1.0, 0.25)[:, None])
        held = np.full(outer.count * CELLS + 1, -1)
        held[outer.wall_index] = np.arange(outer.near_count)
        fills = np.zeros(len(cells), FILL)
        fills["cell"], fills["seat"], fills["fill"], fills["fixed"] = cells, np.where(held[cells] >= 0, held[cells], NONE), -even[0], even[1]
        seats, treads = self._charged(outer, cells, held[cells], np.bincount(seat, walled["body"], len(cells)) > 0)
        paid = np.concatenate([np.concatenate([p[1] for p in plain]), walled["paid"], cells])
        everyone, seat = np.unique(paid, return_inverse=True)
        given = np.zeros(len(everyone), RECEIVER)
        given["cell"], given["cut"] = everyone, grids[0][2][everyone]
        given["solve"] = _shares(given["cut"])[0]
        share = self._spread(outer, everyone, given["cut"], seat, len(table))
        given["first"], given["count"] = share.indptr[:-1], np.diff(share.indptr)
        lists = {}
        for k, name in enumerate(("coarse", "fine")):
            on = np.flatnonzero(walled["depth"] == k)
            faces = np.zeros(len(on), WALL_FACE)
            for word in ("inside", "way", "real"):
                faces[word] = walled[word][on]
            faces["account"] = len(table) + on
            lists[name], lists[name + " count"] = _buffer(faces), len(faces)
        return {"table": _buffer(table), "count": len(table), **lists, "walled": len(walled), "fills": _buffer(fills), "filled": len(fills),
                "cells": _buffer(given), "receivers": len(given), "whose": _buffer(share.indices.astype(np.uint32)), "shares": _buffer(share.data.astype(np.float32)),
                "owing": len(paid), "pool": _zeros(4 * len(paid)), "owed": _zeros(4 * len(paid)), "booked": _zeros(4 * len(fills)),
                "seats": seats, "treads": treads, "unpaid": unpaid}

    @staticmethod
    def _links_of(level):
        """(the level, whether each of its cells is air, which of the cell's links a wall cuts); the last of each is for no cell."""
        cut = np.zeros(level.count * CELLS + 1, np.uint32)
        cut[level.wall_index] = _view(level.near, np.uint32)[1:4 * level.near_count:4]
        return level, np.append(_view(level.flags, np.uint8)[:-CELLS] < SOLID, False), cut

    def _charged(self, outer, cells, own, body):
        """(the wall that each fill is charged to, whether that is the road's share in a cell of a body): the road where only links into
        the road are missing, or else the nearest wall of a body."""
        part, places = np.append(outer.wall_part, -1), outer.cells(cells) + 0.5
        treads, seats = ~body & (own >= 0) & (part[own] != ROAD) & (part[own] >= 0), own.copy()
        open_ = _view(outer.flags, np.uint8)[outer.wall_index] < GHOST
        for kind, wanted in ((body, outer.wall_part != ROAD), (~body & ~treads, outer.wall_part == ROAD)):
            seek, free = np.flatnonzero(kind & ~np.append(wanted, False)[own]), np.flatnonzero(wanted & open_)
            seats[seek] = free[cKDTree(outer.wall_foot[free]).query(places[seek])[1]] if len(free) and len(seek) else -1
        return seats, treads

    def _walled_faces(self, grids, k, covered, start, inside, beyond, way, turn):
        """The accounts of faces near walls on the outer (k = 0) or inner grid: the faces of the cells `inside` towards `way`.

        `beyond` is the coarse cell on the other side. `still` is what the open links would carry in air at rest with a density
        excess of one, and `moving` what the others would carry in air that goes with the wall that cuts them.
        """
        (level, air, cut), outer = grids[k], grids[0][0]
        e, s, t = np.zeros((3, 3), int)
        e[way % 3], s[turn[1]], t[turn[2]] = 1 if way < 3 else -1, 1, 1
        out = np.zeros(len(inside), WALLED)
        out["inside"], out["way"], out["depth"], out["paid"] = level.locate(inside), way, k, -1
        towards, found = np.zeros_like(inside), np.full(len(inside), 9)
        road = np.asarray(self.road if self.road is not None else (0, 0, 0), float)[None]
        for number, (a, b, before, after, part) in enumerate(WAYS):
            c = e + a * s + b * t
            q = 13 + 9 * c[0] + 3 * c[1] + c[2]
            one = inside - before * a * s - after * b * t
            first, last = level.locate(one), level.locate(one + c)
            good = air[first] & air[last] & (cut[first] >> np.uint32(q) & 1 == 0) & (cut[last] >> np.uint32(26 - q) & 1 == 0)
            out["real"] |= good.astype(np.uint32) << np.uint32(number)
            better = good & (abs(a) + abs(b) < found)
            towards[better], found[better] = (one + c)[better], abs(a) + abs(b)
            under = (np.minimum(one[:, 2], one[:, 2] + c[2]) < 0) & (self.road is not None)
            out["body"] |= ~good & ~under
            for name, on, u, excess in (("still", good, road * 0, 1), ("moving", ~good & under, road, 0)):
                there, back = _even(c, excess, u), _even(-c, excess, u)
                out[name] += part * on[:, None] * np.column_stack([(there + back)[:, None] * c, there - back])
        out, towards, beyond = (v[out["real"] > 0] for v in (out, towards, beyond))         # nothing crosses behind a wall
        flags = np.append(_view(outer.flags, np.uint8)[:-CELLS], SOLID)
        for move in AROUND[np.argsort((AROUND ** 2).sum(axis=1), kind="stable")]:
            left = np.flatnonzero(out["paid"] < 0)
            cells = beyond[left] + move
            index = outer.locate(cells)
            good = (flags[index] < GHOST) & ~self._holds(covered, start, cells)
            good[good] = _shares(grids[0][2][index[good]])[1]
            left, cells, index = left[good], cells[good], index[good]
            good = self._same_side(grids[k], towards[left], cells, k)
            out["paid"][left[good]] = index[good]
        return out

    def _same_side(self, grid, start, coarse, k):
        """Whether the straight way from these cells to the middle of the coarse cells meets no wall, link by link."""
        level, air, cut = grid
        goal = np.clip(start, 2 * coarse, 2 * coarse + 1) if k else coarse
        at, free = start.copy(), air[level.locate(start)]
        while (step := np.sign(goal - at)).any():
            free &= self._joined(grid, at, step)[0]
            at += step
        if k:                                                           # the middle is half a link further on
            whole, share = self._joined(grid, at, 2 * (2 * coarse - at) + 1)
            free &= whole | (share >= 0.5)
        return free

    def _joined(self, grid, at, step):
        """(whether the links from the cells `at` along `step` end in air without a wall, how much of each lies before the wall)."""
        level, air, cut = grid
        first, last = level.locate(at), level.locate(at + step)
        q = 13 + step @ np.array([9, 3, 1])
        mine = (cut[first] >> q.astype(np.uint32) & 1) == 1
        whole = air[first] & air[last] & ~mine & ((cut[last] >> (26 - q).astype(np.uint32) & 1) == 0) | (q == 13)
        share = np.where(air[first] & ~mine, 1.0, 0.0)
        on = np.flatnonzero(air[first] & mine)
        if len(on):
            seat = level.wall_sort[np.searchsorted(level.wall_index[level.wall_sort], first[on])]
            before = np.bitwise_count(cut[first[on]] & ((np.uint32(1) << q[on].astype(np.uint32)) - np.uint32(1)))
            share[on] = (_view(level.links, np.uint32)[2 * (_view(level.near, np.uint32)[4 * seat + 2].astype(np.int64) + before)] & 0xFFFF) / 65536
        return whole, share

    def _spread(self, outer, cells, cut, seat, plain):
        """Which share of what each face is owed each of the paid cells gets, [cell, face].

        A face without walls pays the cell beyond it. At a wall the staircase of the cells makes the faces' accounts jump
        from one to the next, though their sum is right. So there the due is shared with the cells of the seam round about, by
        averaging along links that no wall cuts. Every average is as large one way as the other, so the sum stays.
        """
        count, places, links = len(cells), outer.cells(cells), [np.zeros((0, 2), np.int64)]
        for q in range(14, 27):
            beside = outer.locate(places + DIRECTIONS[q])
            there = np.minimum(np.searchsorted(cells, beside), count - 1)
            on = np.flatnonzero((cells[there] == beside) & (cut >> np.uint32(q) & 1 == 0)) if count else np.zeros(0, int)
            links.append(np.column_stack([on, there[on]]))
        a, b = np.concatenate(links).T
        degree = np.bincount(np.concatenate([a, b]), minlength=count)
        flow = 1 / (1 + np.maximum(degree[a], degree[b]))
        mix = coo_matrix((np.concatenate([flow, flow]), (np.concatenate([a, b]), np.concatenate([b, a]))), (count, count)).tocsr()
        mix = mix + diags_array(1 - np.asarray(mix.sum(axis=1)).ravel())
        faces = np.arange(len(seat))
        whole = coo_matrix((np.ones(len(seat)), (seat, faces)), (count, len(seat))).tocsc()
        walled = whole[:, plain:]
        for _ in range(SPREAD):
            walled = mix @ walled
        return hstack([whole[:, :plain], walled]).tocsr()

    def _holds(self, mask, start, cells):
        """mask at these cells, False outside."""
        place = np.where(self.periodic, (cells - start) % mask.shape, cells - start)
        within = ((place >= 0) & (place < mask.shape)).all(axis=1)
        found = np.zeros(len(cells), bool)
        found[within] = mask[tuple(place[within].T)]
        return found

    def _share_walls(self, outer, inner):
        """Where both grids stand at a wall, each force and area is counted once: by the inner one in the coarse cells that are covered.

        That is the border that the air is handed over at. Any other leaves a force in nobody's account.
        """
        if inner.near_count:
            covered, start = self._covered(inner)
            foreign = np.where(self._holds(covered, start, inner.cells(inner.wall_index) // 2), 0, 8)
            _view(inner.near, np.uint32).reshape(-1, 4)[:inner.near_count, 3] += (foreign * EIGHTH).astype(np.uint32)
            inner.wall_area *= 1 - foreign / 8

    def _beside_open(self, covered, start):
        """Covered cells with a neighbour that is not."""
        road = self.road is not None and start[2] <= 0
        open_ = ~covered
        for axis in range(3):
            up, down = _shifted(open_, axis, 1, self.periodic, road, True), _shifted(open_, axis, -1, self.periodic, road, True)
            open_ = open_ | up | down
        return covered & open_

    def _seam(self, source, target, first, targets, grid):
        """Lists for filling the targets from the cubes whose lowest cells are `first`, moved off walls where needed.

        Near a wall each target is looked at by itself: all of its cube must lie on its own side, seen on the inner `grid`.
        """
        usable, thin = np.append(source.usable, False), np.zeros(source.count * CELLS + 1, bool)
        thin[source.wall_index[source.wall_thin]] = True
        index = source.locate((first[:, None] + CUBE).reshape(-1, 3)).reshape(-1, 8)
        easy = (usable[index] & ~thin[index]).all(axis=1)
        rows = [(np.flatnonzero(easy), index[easy], np.zeros((easy.sum(), 3), int), targets[easy])]
        patch, place = np.nonzero((targets >= 0) & ~easy[:, None])
        filled, moved, taken = target.cells(targets[patch, place]), np.zeros((len(patch), 3), int), np.full((len(patch), 8), -1, np.int64)
        left = np.arange(len(patch))
        for move in AROUND[np.argsort((AROUND ** 2).sum(axis=1), kind="stable")]:          # one cell beyond the cube; further would be a guess
            cubes = first[patch[left]][:, None] + move + CUBE
            found = source.locate(cubes.reshape(-1, 3)).reshape(-1, 8)
            good = usable[found].all(axis=1)
            good[good] = self._one_side(grid, target, filled[left[good]], cubes[good])
            taken[left[good]], moved[left[good]] = found[good], move
            left = left[~good]
        self.cramped += len(left)
        if len(left):                                                   # too tight for a cube of air: take the nearest cell on this side as it is
            if len(left) > 0.03 * (targets >= 0).sum() + 10:
                raise ValueError(f"{len(left)} of {(targets >= 0).sum()} places of a seam between levels {source.depth} and {target.depth} have no air beside them.")
            air = np.flatnonzero(source.usable)
            middle = (filled[left] + 0.5) * 2.0 ** (source.depth - target.depth)
            near = air[cKDTree(source.cells(air) + 0.5).query(middle, k=min(12, len(air)))[1].reshape(len(left), -1)]
            fits = np.stack([self._one_side(grid, target, filled[left], np.repeat(source.cells(n)[:, None], 8, axis=1)) for n in near.T], axis=1)
            taken[left] = near[np.arange(len(left)), fits.argmax(axis=1)][:, None]
            moved[left] = 0
        key = np.column_stack([patch, moved, taken[:, 0]])
        shared, seat = np.unique(key, axis=0, return_inverse=True)
        cubes, wanted = np.zeros((len(shared), 8), np.int64), np.full((len(shared), 8), -1, np.int64)
        cubes[seat], wanted[seat, place] = taken, targets[patch, place]
        rows.append((shared[:, 0], cubes, shared[:, 1:4], wanted))
        index, offset, targets = (np.concatenate([r[k] for r in rows]) for k in (1, 2, 3))
        unique, notes = np.unique(index, return_inverse=True)
        patches = np.zeros(len(index), PATCH)
        patches["notes"], patches["offset"] = notes.reshape(index.shape), -offset
        patches["target"], patches["near"] = np.where(targets >= 0, targets, NONE), self._seats(target, targets)
        walled = (patches["near"] != NONE).any(axis=1)
        patches = patches[np.argsort(walled, kind="stable")]            # those without a wall first: their kernel is much shorter
        return {"source": source, "target": target, "read": (_buffer(np.column_stack([unique, self._seats(source, unique)]).astype(np.uint32)), len(unique)),
                "write": (_buffer(patches), len(patches)), "free": int((~walled).sum()), "notes": _zeros(17 * len(unique)), "single": source.depth > target.depth}

    def _one_side(self, grid, target, filled, cubes):
        """Whether no wall stands between the cells of `target` that are to be filled and any of the 8 cells of their cubes in the other grid."""
        ones = np.repeat(filled, 8, axis=0)
        fine, coarse = (ones, cubes.reshape(-1, 3)) if target is grid[0] else (cubes.reshape(-1, 3), ones)
        return self._same_side(grid, fine, coarse, 1).reshape(-1, 8).all(axis=1) if len(filled) else np.zeros(0, bool)

    @staticmethod
    def _seats(level, index):
        """Places of these cells among those at walls, NONE for the others."""
        if not level.near_count:
            return np.full(np.shape(index), NONE)
        seat = level.wall_sort[np.clip(np.searchsorted(level.wall_index[level.wall_sort], index), 0, level.near_count - 1)]
        return np.where((np.asarray(index) >= 0) & (level.wall_index[seat] == index), seat, NONE)

    def _find_faces(self):
        """Cells of the faces of the coarsest grid, x first, so that edges mirror finished cells."""
        level, self._face_lists = self.levels[0], []
        flags = _view(level.flags, np.uint8)[:-CELLS].reshape(-1, 8, 8, 8)
        self.outlet = None
        for axis, name in enumerate("xyz"):
            last = level.region.mask.shape[axis] - 1
            for upper, (sign, at, layer) in enumerate((("-", 0, 0), ("+", last, 7))):
                kind = self.faces[name + sign]
                if kind in ("periodic", "road"):
                    continue
                own = np.flatnonzero(level.blocks[:, axis] == at)
                sheet = np.moveaxis(np.arange(CELLS).reshape(8, 8, 8), axis, 0)[layer].ravel()
                index = (own[:, None] * CELLS + sheet).ravel()
                index = index[flags.ravel()[index] == GHOST]
                entry = {"kind": kind, "axis": axis, "upper": bool(upper), "list": _buffer(index.astype(np.uint32)), "count": len(index)}
                self._face_lists.append(entry)
                if kind == "inlet":
                    entry["slow"] = _zeros(len(index))
                if kind == "outlet":
                    self.outlet = {**entry, "excess": _buffer(np.zeros(1, np.float32)), "rows": _zeros(2 * (len(index) // 64 + 1))}
                elif kind not in ("inlet", "slip"):
                    raise ValueError(f"Unknown face {kind!r}.")

    def _strips(self, widths, strength=0.15):
        """How far each step pulls the cells of the coarsest grid back to their mean: most at a face, nothing `widths` cells from it."""
        level = self.levels[0]
        place, size = level.cells(np.arange(level.count * CELLS)) + 0.5, np.array(level.region.mask.shape) * EDGE - 2
        pull = np.zeros(level.count * CELLS + CELLS, np.float32)
        for axis in range(3):
            for width, away in ((widths[2 * axis], place[:, axis]), (widths[2 * axis + 1], size[axis] - place[:, axis])):
                if width > 0:
                    pull[:-CELLS] = np.maximum(pull[:-CELLS], strength * np.clip(1 - away / width, 0, 1) ** 2)
        self._slow = _zeros(4 * len(pull))
        return _buffer(pull)

    # --- Metal plumbing -----------------------------------------------------------------------

    def _pipeline(self, name, **settings):
        key = (name, *sorted(settings.items()))
        if key not in self._pipelines:
            import Metal
            constants = Metal.MTLFunctionConstantValues.alloc().init()
            for word, index in CONSTANTS.items():
                value, unsigned = settings.get(word, False), word == "axis"
                raw = np.array([value], np.uint32 if unsigned else np.bool_)
                constants.setConstantValue_type_atIndex_(raw.ctypes.data, Metal.MTLDataTypeUInt if unsigned else Metal.MTLDataTypeBool, index)
            function, error = _library(self.half).newFunctionWithName_constantValues_error_(name, constants, None)
            if function is None:
                raise RuntimeError(str(error))
            pipeline, error = _device().newComputePipelineStateWithFunction_error_(function, None)
            if pipeline is None:
                raise RuntimeError(str(error))
            self._pipelines[key] = pipeline
        return self._pipelines[key]

    def _bind(self, encoder, level):
        for index, buffer in enumerate((level.populations, level.flags, None, level.beside, level.corner, level.tally, level.walls, level.near,
                                        level.links, level.airs, level.load, level.skins, level.skin_sum, level.whole, level.chunks, level.sums)):
            if buffer is not None:
                encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        encoder.setBuffer_offset_atIndex_(level.tread, 0, 24)
        encoder.setBuffer_offset_atIndex_(level.gone, 0, 25)
        encoder.setBytes_length_atIndex_(level.params.tobytes(), level.params.nbytes, 2)

    @staticmethod
    def _dispatch(encoder, pipeline, *size):
        if not all(size):
            return
        width = min(pipeline.maxTotalThreadsPerThreadgroup(), CELLS) if len(size) == 2 else pipeline.threadExecutionWidth()
        encoder.setComputePipelineState_(pipeline)
        encoder.dispatchThreads_threadsPerThreadgroup_((*size, 1, 1)[:3], (min(width, size[0]), 1, 1))

    def _commands(self, encode):
        """Run one command buffer to its end and return its GPU seconds."""
        commands = self.queue.commandBuffer()
        encoder = commands.computeCommandEncoder()
        encode(encoder)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if commands.error() is not None:
            raise RuntimeError(str(commands.error()))
        return commands.GPUEndTime() - commands.GPUStartTime()

    # --- State --------------------------------------------------------------------------------

    def set_state(self, air):
        """Start again from equilibrium. `air` maps places (n, 3) in coarsest cells to (velocity (n, 3), density excess), or holds one
        array per level with both for every cell, as SparseTunnel.instant gives them."""
        for level in self.levels:
            size = 4096
            state = _zeros(4 * CELLS * size)
            view = _view(state).reshape(-1, 4)
            solid = _view(level.flags, np.uint8) >= SOLID
            level.time = 0
            for first in range(0, level.count, size):
                index = np.arange(first * CELLS, min(first + size, level.count) * CELLS)
                velocity, excess = (air((level.cells(index) + 0.5) / 2.0 ** level.depth) if callable(air)
                                    else (air[level.depth][index, :3], air[level.depth][index, 3]))
                view[:len(index), :3], view[:len(index), 3] = velocity, excess
                view[:len(index)][solid[index]] = 0
                near = np.searchsorted(level.wall_index[level.wall_sort], [index[0], index[-1] + 1])
                seats = level.wall_sort[near[0]:near[1]]
                _view(level.airs).reshape(-1, 4)[seats] = view[level.wall_index[seats] - index[0]]

                def encode(encoder):
                    self._bind(encoder, level)
                    encoder.setBuffer_offset_atIndex_(state, 0, 18)
                    encoder.setBytes_length_atIndex_(np.uint32(first).tobytes(), 4, 20)
                    self._dispatch(encoder, self._pipeline("sparse_start"), CELLS, len(index) // CELLS)
                self._commands(encode)
        self.moved = 0                                      # steps of the coarsest grid so far
        if self._calm is not None:
            _view(self._slow).reshape(-1, 4)[:] = (*self.inlet, 0.0)
        for face in self._face_lists:
            if "slow" in face:
                _view(face["slow"])[:] = 0

    def reset(self):
        """Forget the statistics. The flow goes on."""
        self.tallies = 0
        for level in self.levels:
            level.tally = _zeros((level.count + 1) * CELLS * FIELDS)
            level.skin_sum, level.whole = _zeros(6 * level.near_count), _zeros(6 * level.near_count)
            level.tread = _zeros(2 * level.near_count)      # what cells at a body give to the road: since the last sample, and in all
        self.weighed = 0
        for level in self.levels[1:]:
            _view(level.faces["owed"])[:] = 0
            _view(level.faces["booked"])[:] = 0

    def watch(self, level, index):
        """What `look` needs to read these cells of a level again and again: (buffer, how many)."""
        index = np.asarray(index, np.int64)
        seat = np.full(len(index), NONE, np.uint32)
        if level.near_count:
            place = np.clip(np.searchsorted(level.wall_index[level.wall_sort], index), 0, level.near_count - 1)
            found = level.wall_sort[place]
            on = level.wall_index[found] == index
            seat[on] = found[on]
        return _buffer(np.stack([index.astype(np.uint32), seat], axis=1)), len(index)

    def look(self, level, watched):
        """(velocity [n, 3], density excess) now in the cells of a level with these indices, or in those of `watch`."""
        pairs, count = watched if isinstance(watched, tuple) else self.watch(level, watched)
        out = _zeros(4 * count)

        def encode(encoder):
            self._bind(encoder, level)
            encoder.setBuffer_offset_atIndex_(pairs, 0, 18)
            encoder.setBuffer_offset_atIndex_(out, 0, 19)
            self._dispatch(encoder, self._pipeline("sparse_look", odd=level.time % 2 == 0), count)
        self._commands(encode)
        air = _view(out).reshape(-1, 4)[:count].copy()
        return air[:, :3], air[:, 3]

    def stored(self):
        """Momentum of the air along x now in each column of coarsest cells from cell 0 on, in their units: every place counted once."""
        out = np.zeros(self.levels[0].region.mask.shape[0] * EDGE)
        for level in self.levels:
            covered, start = self._covered(level) if level.depth else (None, None)
            for blocks in np.array_split(np.arange(level.count), level.count // 4096 + 1):
                index = (blocks[:, None] * CELLS + np.arange(CELLS)).ravel()
                index = index[_view(level.flags, np.uint8)[index] < GHOST]
                place = level.cells(index)
                if level.depth:                             # the fine cells of the coarse ones that they stand in for
                    outer = place // 2 - start
                    outer = np.where(self.periodic, outer % covered.shape, outer)
                    good = ((outer >= 0) & (outer < covered.shape)).all(axis=1)
                    good[good] = covered[tuple(outer[good].T)]
                    index, place = index[good], place[good]
                velocity, excess = self.look(level, index)
                out += np.bincount(np.maximum(place[:, 0] >> level.depth, 0), (1 + excess.astype(float)) * velocity[:, 0], len(out)) / 8 ** level.depth
        return out

    def means(self, level, index, fields=range(FIELDS)):
        """Averages of the chosen fields in the cells with these indices, (n, len(fields))."""
        sums = _view(level.tally).reshape(-1, FIELDS, CELLS)
        block, within = index // CELLS, index % CELLS
        return np.stack([sums[block, k, within] for k in fields], axis=-1) / max(self.tallies, 1)

    # --- Time stepping ------------------------------------------------------------------------

    def _plan(self):
        """The order of everything in one step of the coarsest grid: (kind, level, whether it is the level's last step)."""
        order = []

        def advance(k, last):
            if self.repay is not None:                      # what crosses is counted just before it does
                if k:
                    order.append(("cross", k, False))
                if k + 1 < len(self.levels):
                    order.append(("cross-coarse", k + 1, False))
            order.append(("step", k, last))
            if k + 1 < len(self.levels):
                advance(k + 1, False)
                advance(k + 1, last)
                order.append(("give", k + 1, last))
                order.append(("refill", k + 1, last))
                if self.repay is not None:
                    order.append(("repay", k + 1, last))
        advance(0, True)
        return order

    @property
    def work(self):
        """Cell updates in one step of the coarsest grid."""
        return sum(level.fluid_cells * 2 ** level.depth for level in self.levels)

    def _encode(self, encoder, kind, k, tally):
        level = self.levels[k]
        if kind == "step":
            settings = {"odd": level.time % 2 == 1, "tally": tally, "sponge": k == 0 and self.sponge[2] > 0}
            self._bind(encoder, level)
            calm = {"calm": True} if k == 0 and self._calm is not None else {}
            if calm:
                encoder.setBuffer_offset_atIndex_(self._calm, 0, 21)
                encoder.setBuffer_offset_atIndex_(self._slow, 0, 22)
            self._dispatch(encoder, self._pipeline("sparse_step", **settings, **calm), CELLS, level.count)
            self._dispatch(encoder, self._pipeline("sparse_near", weigh=len(level.owners) > 0, **settings), level.near_count)
            if k == 0:
                self._encode_faces(encoder, level)
            level.time += 1
            if self._stirred and self._stirred["level"] == k:
                self._encode_stir(encoder, level)
        elif kind in ("cross", "cross-coarse", "repay"):
            faces, on = level.faces, level if kind == "cross" else self.levels[k - 1]
            self._bind(encoder, on)
            odd = on.time % 2 == 0
            if kind == "repay":
                for place, name in ((18, "cells"), (19, "pool"), (22, "whose"), (23, "shares")):
                    encoder.setBuffer_offset_atIndex_(faces[name], 0, place)
                encoder.setBytes_length_atIndex_(np.float32(self.repay).tobytes(), 4, 20)
                if self.repay:
                    self._dispatch(encoder, self._pipeline("sparse_repay", odd=odd), faces["receivers"])
                encoder.setBuffer_offset_atIndex_(faces["owed"], 0, 21)
                self._dispatch(encoder, self._pipeline("sparse_settle"), faces["owing"])
                return
            single = {"single": True} if kind == "cross-coarse" else {}
            lists = [("sparse_cross", "table", faces["count"])]
            lists += [("sparse_cross_wall", "coarse", faces["coarse count"]), ("sparse_fill", "fills", faces["filled"])] if single else [("sparse_cross_wall", "fine", faces["fine count"])]
            encoder.setBuffer_offset_atIndex_(faces["pool"], 0, 19)
            encoder.setBuffer_offset_atIndex_(faces["booked"], 0, 20)
            encoder.setBytes_length_atIndex_(np.uint32(faces["owing"] - faces["filled"]).tobytes(), 4, 21)
            for name, table, count in lists:
                encoder.setBuffer_offset_atIndex_(faces[table], 0, 18)
                self._dispatch(encoder, self._pipeline(name, odd=odd, **single), count)
        else:
            seam = level.give if kind == "give" else level.refill
            (listed, count), (patches, every), free = seam["read"], seam["write"], seam["free"]
            for part, name, buffer, first, number, how in ((seam["source"], "sparse_read", listed, 0, count, {}),
                                                           (seam["target"], "sparse_write", patches, 0, free, {}),
                                                           (seam["target"], "sparse_write", patches, free, every - free, {"walled": True})):
                self._bind(encoder, part)
                encoder.setBuffer_offset_atIndex_(buffer, first * PATCH.itemsize, 18)
                encoder.setBuffer_offset_atIndex_(seam["notes"], 0, 19)
                if name == "sparse_write":
                    how = {**how, **({"single": True} if seam["single"] else {}), **({"sponge": True} if part.depth == 0 and self.sponge[2] > 0 else {})}
                self._dispatch(encoder, self._pipeline(name, odd=part.time % 2 == 0, **how), number)

    def stir(self, k, index, low, length, waves):
        """Give the air that crosses the cells `index` of level k the velocities of `waves`, a pattern that moves with it.

        The slab begins at `low` and is `length` long (cells of the level, along x). One row per wave: amplitude (3,
        lattice speed, across the wave), phase, wave number (3, per cell).
        """
        waves = np.asarray(waves, np.float32)
        table = np.zeros((len(waves), 8), np.float32)
        table[:, :7] = waves
        self._stirred = {"level": k, "list": _buffer(np.asarray(index, np.uint32)), "count": len(index), "waves": _buffer(table), "number": len(waves),
                         "low": low, "length": length}

    def _encode_stir(self, encoder, level):
        held, speed = self._stirred, self.inlet[0]
        words = np.zeros(1, [("moved", np.float32), ("low", np.float32), ("length", np.float32), ("steps", np.float32), ("count", np.uint32)])
        words[0] = (speed * level.time, held["low"], held["length"], held["length"] / speed, held["number"])
        encoder.setBuffer_offset_atIndex_(held["list"], 0, 18)
        encoder.setBuffer_offset_atIndex_(held["waves"], 0, 19)
        encoder.setBytes_length_atIndex_(words.tobytes(), words.nbytes, 20)
        self._dispatch(encoder, self._pipeline("sparse_stir", odd=level.time % 2 == 0), held["count"])

    def _encode_faces(self, encoder, level):
        odd = level.time % 2 == 1
        if self.outlet:
            encoder.setBuffer_offset_atIndex_(self.outlet["list"], 0, 18)
            encoder.setBuffer_offset_atIndex_(self.outlet["rows"], 0, 19)
            encoder.setBuffer_offset_atIndex_(self.outlet["excess"], 0, 17)
            encoder.setBytes_length_atIndex_(np.uint32(self.outlet["count"]).tobytes(), 4, 20)
            self._dispatch(encoder, self._pipeline("sparse_outlet", odd=odd), self.outlet["count"] // 64 + 1)
            self._dispatch(encoder, self._pipeline("sparse_outlet_mean", odd=odd), 1)
        for face in self._face_lists:
            encoder.setBuffer_offset_atIndex_(face["list"], 0, 18)
            name = "sparse_slip" if face["kind"] == "slip" else "sparse_open"
            soft = {"yield": True} if face["kind"] == "inlet" and self.soft else {}
            if soft:
                encoder.setBuffer_offset_atIndex_(face["slow"], 0, 23)
            self._dispatch(encoder, self._pipeline(name, **soft, odd=odd, axis=face["axis"], upper=face["upper"], outlet=face["kind"] == "outlet"), face["count"])

    def run(self, steps, sample=1, tally=0, about=(0.0, 0.0, 0.0), busy=0.12):
        """Take `steps` of the coarsest grid. Returns (sums, GPU seconds).

        sums[i, part] holds force, its share along the normals and moment about the point `about` (coarsest cells), nine
        numbers in the lattice units of the coarsest grid, averaged over the i-th `sample` steps. Every `tally`-th step is
        added to the statistics. `busy` bounds one command buffer (s), so that the screen stays responsive.
        """
        found, seconds, todo = [], 0.0, []
        rate = getattr(self, "_rate", 3e8)
        for done in range(1, steps + 1):
            counted = tally and (self.moved + done) % tally == 0
            todo += [(kind, k, bool(counted) and last) for kind, k, last in self._schedule]
            self.tallies += int(bool(counted))
            if done % sample and done < steps:
                continue
            start = 0
            while start < len(todo):                        # as many operations as fit in the time
                stop, cost = start, 0
                while stop < len(todo) and (stop == start or cost < busy * rate):
                    cost += self.levels[todo[stop][1]].fluid_cells if todo[stop][0] == "step" else 0
                    stop += 1

                def encode(encoder):
                    for step in todo[start:stop]:
                        self._encode(encoder, *step)
                spent = self._commands(encode)
                seconds += spent
                if cost > 1e6:
                    rate = self._rate = 0.7 * rate + 0.3 * cost / max(spent, 1e-6)
                start = stop
            todo = []
            found.append(self._weigh(sample if done % sample == 0 else done % sample, about, bool(tally)))
        self.moved += steps
        return np.array(found), seconds

    def _weigh(self, steps, about, keep):
        """Force, normal force and moment of each part over the steps since the last call, and with `keep` add them to the long sums."""
        total = np.zeros((len(self.motions) + 1, 9))        # the last row is the road's, which is no part of the body
        self.weighed += steps if keep else 0
        for level in self.levels:
            if not len(level.owners):
                continue
            scale = 2.0 ** level.depth
            point = (np.asarray(about) * scale - 0.5).astype(np.float32)

            def encode(encoder):
                self._bind(encoder, level)
                encoder.setBytes_length_atIndex_(point.tobytes(), 12, 16)
                encoder.setBytes_length_atIndex_(np.uint32(keep).tobytes(), 4, 20)
                self._dispatch(encoder, self._pipeline("sparse_gather"), len(level.owners))
            self._commands(encode)
            sums = _view(level.sums).reshape(-1, 9)[:len(level.owners)].astype(float) / (steps * scale) / scale ** 2
            sums[:, 6:] /= scale
            np.add.at(total, np.where(level.owners == ROAD, len(self.motions), level.owners), sums)
        for outer, inner in zip(self.levels, self.levels[1:]):
            if self.repay and inner.faces["filled"]:
                self._charge(outer, inner.faces, total, steps, about, keep)
        return total[:-1]

    def _charge(self, outer, faces, total, steps, about, keep):
        """The pressure that the seams' accounts filled in where links end in a wall is a force on that wall: the links do not hold it."""
        booked, on = _view(faces["booked"]).reshape(-1, 4)[:faces["filled"]], faces["seats"] >= 0
        seats, treads, force, scale = faces["seats"][on], faces["treads"][on], -booked[on, :3].astype(float), 2.0 ** outer.depth
        booked[:] = 0
        part = np.where(treads | (outer.wall_part[seats] == ROAD), len(self.motions), outer.wall_part[seats])
        arm = outer.wall_foot[seats] / scale - np.asarray(about)
        np.add.at(total, part, np.concatenate([force, 0 * force, np.cross(arm, force)], axis=1) / (steps * scale) / scale ** 2)
        if keep:
            np.add.at(_view(outer.whole).reshape(-1, 6)[:, :3], seats[~treads], force[~treads])
            np.add.at(_view(outer.tread).reshape(-1, 2)[:, 1], seats[treads], force[treads, 0])

    # --- Checkpoint ---------------------------------------------------------------------------

    def _averages(self):
        """The slow averages that the faces keep."""
        return ([self._slow] if self._calm is not None else []) + [face["slow"] for face in self._face_lists if "slow" in face]

    def save(self, folder):
        """Everything that a later `restore` needs to go on as if nothing had happened."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for level in self.levels:
            for name in ("populations", "airs", "load", "tally", "skin_sum", "whole", "tread"):
                np.save(folder / f"{name}-{level.depth}.npy", _view(getattr(level, name), np.float16 if name == "populations" and self.half else np.float32))
        excess = float(_view(self.outlet["excess"])[0]) if self.outlet else 0.0
        for k, buffer in enumerate(self._averages()):
            np.save(folder / f"slow-{k}.npy", _view(buffer))
        for level in self.levels[1:]:                       # what the seams still owe; nothing, unless they repay slowly
            np.save(folder / f"pool-{level.depth}.npy", _view(level.faces["pool"]))
        (folder / "state.json").write_text(json.dumps({"moved": self.moved, "tallies": self.tallies, "weighed": self.weighed, "excess": excess,
                                                        "times": [v.time for v in self.levels], "cells": [v.count for v in self.levels]}))

    def restore(self, folder):
        folder = Path(folder)
        if not (folder / "tread-0.npy").exists():
            raise ValueError(f"{folder} holds no checkpoint, or one from before 27 December 2026, which lacks sums that are kept now.")
        state = json.loads((folder / "state.json").read_text())
        if state["cells"] != [level.count for level in self.levels]:
            raise ValueError("The checkpoint belongs to another grid.")
        for level, time in zip(self.levels, state["times"]):
            level.time = time
            for name in ("populations", "airs", "load", "tally", "skin_sum", "whole", "tread"):
                _view(getattr(level, name), np.uint8)[:] = np.load(folder / f"{name}-{level.depth}.npy", mmap_mode="r").view(np.uint8)
        for k, buffer in enumerate(self._averages()):
            _view(buffer)[:] = np.load(folder / f"slow-{k}.npy")
        for level in self.levels[1:]:
            _view(level.faces["pool"])[:] = np.load(folder / f"pool-{level.depth}.npy")
        self.moved, self.tallies, self.weighed = state["moved"], state["tallies"], state["weighed"]
        if self.outlet:
            _view(self.outlet["excess"])[0] = state["excess"]


def _packed(share, part, normal, thin):
    """Links as sparse.metal reads them: 16 bits for the share, 6 for the part, one for a wall between two cells of air, 16 for each of the
    two numbers of the normal on an octahedron."""
    normal = np.asarray(normal, float).reshape(-1, 3)
    flat = normal / np.maximum(np.abs(normal).sum(axis=1, keepdims=True), 1e-30)
    signs = np.where(flat[:, :2] >= 0, 1.0, -1.0)
    e = np.where(flat[:, 2:] < 0, (1 - np.abs(flat[:, 1::-1])) * signs, flat[:, :2])
    e = np.round((np.clip(e, -1, 1) + 1) * 32767).astype(np.uint32)
    share = np.clip(np.asarray(share, float) * 65536, 0, 65535).astype(np.uint32)
    return np.column_stack([share | np.asarray(part, np.uint32) << 16 | np.asarray(thin, np.uint32) << 31, e[:, 0] | e[:, 1] << 16])


# --- A body in a tunnel -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Box:
    """Air that wants cells no larger than `cell`, between two corners; all in metres."""

    cell: float
    low: tuple
    high: tuple


@dataclass(frozen=True)
class Gusts:
    """Turbulence of the oncoming air, made in the box from `low` to `high` (m), which the air crosses along x.

    Waves of all directions, with lengths from `size` / 2 to 2 `size` and equal shares of the energy, move with the air.
    `intensity` is the rms of each component over the wind speed as they leave the box; from there it decays.
    """

    intensity: float
    size: float
    low: tuple
    high: tuple
    number: int = 128
    seed: int = 1


@dataclass
class Reading:
    """Averages over part of a run. Areas are forces over the dynamic pressure, m2; axes x back, y left, z up."""

    names: tuple
    area: np.ndarray                # [part, 3] of the whole force
    pressure_area: np.ndarray       # [part, 3] of the pressure alone; the rest is friction
    volume: np.ndarray              # [part, 3] moment about the point given, over the dynamic pressure, m3
    drag_area: float
    drag_area_error: float          # standard error of the time average, from batch means
    lift_area: float
    lift_area_error: float
    halves: tuple                   # drag area in the first and in the second half
    lengths: float                  # body lengths of air averaged


@dataclass
class Field:
    """Air on a uniform box, m; velocity over U, pressure as Cp. nan inside solids."""

    low: np.ndarray
    cell: float
    velocity: np.ndarray
    pressure: np.ndarray
    solid: np.ndarray
    rms: np.ndarray = None          # of the velocity over U, all three components together
    pressure_rms: np.ndarray = None
    stresses: np.ndarray = None     # [..., 6] uu, vv, ww, uv, uw, vw over U^2


class SparseTunnel:
    """A surface.Body in moving air. `cell` is the finest, in metres; each of the `levels` grids round it doubles it.

    `shell` is how far, in its own cells, the finest grid reaches from the surface, and `wrap` the same for the
    grids round it. Behind the body the finest grid goes on for `trail` cells, half as thick, because a thin wake that
    crosses a seam gains mass there. `boxes` ask for fine cells elsewhere, such as in the wake. `margins` is the free space
    ahead, behind, at each side and above (and below without a road) in body lengths. A road lies at z = 0.
    `focus` puts the finest cells on some of the walls only: a function of (places, parts, normals) of the cells at the
    walls that says which (true or 1); where it says -1, no finest cell comes near, because a seam through a gap or a
    turning part goes wrong. The rest of the body then has cells twice as large.
    A `soft` inlet lets sound out. A strip along it, `calm` of the way to the body wide, swallows sound as well; if
    `calm` is a pair, the second number does the same at the sides and above. The strip holds the air there near what
    it was at the start for tens of lengths, so it is for open air, not for a tunnel whose walls count.
    `span` makes the body endless along y: the box is that wide and periodic. `climb_deg` tilts the wind upwards;
    floor and roof are then joined instead of being walls. `shift` moves the grid by a part of a finest cell against
    the body, which must not matter.
    """

    def __init__(self, body, cell, levels=5, speed=20.0, density=1.2, viscosity=AIR_VISCOSITY, road=True, moving_road=True,
                 shell=12, wrap=8, trail=0, boxes=(), margins=(1.0, 2.5, 0.8, 0.9), lattice_speed=0.1, half_storage=True, span=None,
                 length=None, about=None, seed=0, climb_deg=None, shift=(0.0, 0.0, 0.0), gusts=None, calm=0.0, soft=True, focus=None, repay=1.0):
        self.body, self.cell, self.speed, self.density, self.lattice_speed = body, cell, speed, density, lattice_speed
        self.length = length or body.length
        self.reynolds = speed * self.length / viscosity
        self.coarse = cell * 2 ** (levels - 1)
        coarse, low, high = self.coarse, body.bounds[0], body.bounds[1]
        ahead, behind, side, above = (m * self.length for m in margins)
        blocks = np.zeros(3, int)
        blocks[0] = np.ceil((ahead + high[0] - low[0] + behind) / coarse / EDGE)
        self.origin = np.array([low[0] - ahead, 0.0, 0.0])
        middle = 0.5 * (low + high)
        if span:
            blocks[1] = max(1, round(span / coarse / EDGE))
            if abs(blocks[1] * EDGE * coarse / span - 1) > 1e-6:
                raise ValueError(f"The span must be a multiple of {EDGE * coarse} m.")
            self.origin[1] = 0.0
        else:
            blocks[1] = 2 * np.ceil(((high[1] - low[1]) / 2 + side) / coarse / EDGE)
            self.origin[1] = middle[1] - (4 * blocks[1] - 1) * coarse
        if road:
            blocks[2] = np.ceil((high[2] + above) / coarse / EDGE)
        else:
            blocks[2] = 2 * np.ceil(((high[2] - low[2]) / 2 + above) / coarse / EDGE)
            self.origin[2] = middle[2] - (4 * blocks[2] - 1) * coarse
        self.blocks = blocks
        self.origin -= np.asarray(shift) * cell
        if road and (climb_deg is not None or shift[2]):
            raise ValueError("Over a road the wind is level and the cells begin at the road.")
        periodic = np.array([False, bool(span), climb_deg is not None])
        self.blockage = body.frontal_area / ((blocks[1:] * EDGE - (0 if span else 2)) * coarse).prod() if not span else 0.0

        finest = levels - 1
        box = self._box(finest, low - (shell + 9) * cell, high + (shell + 9 + np.array([trail, 0, 0])) * cell, periodic, road)
        start, shape = box[0] * EDGE - 1, (box[1] - box[0]) * EDGE
        cuts = {finest: surface.cut(body, self.origin, cell, start, shape, tuple(periodic), road)}
        chosen = None
        if focus is not None:                               # then walls stand on the next level too
            chosen = focus(self.origin + (cuts[finest].low + cuts[finest].cells + 0.5) * cell, cuts[finest].owner, cuts[finest].towards)
            wide = self._box(finest - 1, low - (wrap + 9) * 2 * cell, high + (wrap + 9) * 2 * cell, periodic, road)
            cuts[finest - 1] = surface.cut(body, self.origin, 2 * cell, wide[0] * EDGE - 1, (wide[1] - wide[0]) * EDGE, tuple(periodic), road)
        regions = self._regions(cuts, chosen, levels, shell, wrap, trail, boxes, periodic, road)
        climb = np.radians(climb_deg or 0.0)
        wind = (lattice_speed * float(np.cos(climb)), 0.0, lattice_speed * float(np.sin(climb)))
        motions = [((0.0, 0.0, 0.0), np.array(p.rotation) * coarse / speed * lattice_speed, (np.array(p.centre) - self.origin) / coarse) for p in body.parts]
        faces = ("inlet", "outlet", *(("periodic",) * 2 if span else ("slip",) * 2),
                 *(("periodic",) * 2 if periodic[2] else ("road" if road else "slip", "slip")))
        sponge = int(0.25 * behind / coarse)
        self.lattice = SparseLattice(tuple(blocks), lattice_speed * self.length / coarse / self.reynolds, faces, regions, cuts, motions,
                                     (wind if moving_road else (0.0,) * 3) if road else None, wind, sponge=sponge, sponge_viscosity=0.02, half_storage=half_storage,
                                     calm=self._calm_widths(calm, ahead, side, above, road, periodic), soft=soft, repay=repay)
        del cuts
        self.about = np.array([middle[0], middle[1], 0.0] if about is None else about, float)
        self.names = tuple(p.name for p in body.parts)
        random = np.random.default_rng(seed)
        self.lattice.set_state(lambda x: (np.array(wind) + lattice_speed * random.uniform(-0.01, 0.01, x.shape), 0.0))
        self.samples, self.sample_lengths = np.zeros((0, len(body.parts), 9)), None
        self.seconds, self.winds, self._gate, self._stored = 0.0, [], None, []
        if gusts is not None:
            self._make_gusts(gusts, span)

    def _calm_widths(self, calm, ahead, side, above, road, periodic):
        front, aside = calm if np.ndim(calm) else (calm, 0.0)
        widths = np.array([front * ahead, 0, aside * side, aside * side, 0 if road else aside * above, aside * above]) / self.coarse
        return np.where(np.repeat(periodic, 2), 0, widths)

    def _make_gusts(self, gusts, span):
        """Let the finest level that fills the box stir the air there."""
        if self.lattice.half:
            raise ValueError("Gusts need 32-bit storage: 16 bits round most of each step's small push away.")
        ends = self.origin + np.array([np.zeros(3), self.blocks * EDGE - np.where(self.lattice.periodic, 0, 2)]) * self.coarse
        low, high = np.maximum(gusts.low, ends[0]), np.minimum(gusts.high, ends[1])
        for level in self.lattice.levels[::-1]:
            cell = self.coarse / 2 ** level.depth
            index = np.arange(level.count * CELLS)
            place = self.origin + (level.cells(index) + 0.5) * cell
            index = index[level.usable_air[:-CELLS] & ((place > low) & (place < high)).all(axis=1)]
            if len(index) * cell ** 3 > 0.9 * np.prod(high - low):
                break
        else:
            raise ValueError("No level fills the box of the gusts: walls or the edge of a finer grid are in it.")
        if cell > gusts.size / 8:
            raise ValueError(f"The cells there are {cell:.2g} m, too large for gusts of {gusts.size:.2g} m. Ask for a Box of finer ones.")
        random = np.random.default_rng(gusts.seed)
        towards = random.normal(size=(gusts.number, 3))
        waves = 2 * np.pi / (gusts.size * 2 ** random.uniform(-1, 1, gusts.number))[:, None] * towards / np.linalg.norm(towards, axis=1)[:, None]
        if span:                                                # whole waves across an endless body
            waves[:, 1] = np.round(waves[:, 1] * span / (2 * np.pi)) * 2 * np.pi / span
        across = np.cross(waves, random.normal(size=(gusts.number, 3)))
        across /= np.linalg.norm(across, axis=1)[:, None]
        speed = gusts.intensity * self.lattice_speed * np.sqrt(6 / gusts.number) * across       # three components, and cos^2 is 1/2
        start = (low[0] - self.origin[0]) / cell
        phase = random.uniform(0, 2 * np.pi, gusts.number)
        self.lattice.stir(level.depth, index, start, (high[0] - low[0]) / cell, np.column_stack([speed, phase, waves * cell]))

    # --- Which blocks -------------------------------------------------------------------------

    def _box(self, depth, low, high, periodic, road):
        """Corners, in blocks of a level, of a box in metres."""
        cell = self.coarse / 2 ** depth
        first = np.floor(((low - self.origin) / cell + 1) / EDGE).astype(int)
        last = np.floor(((high - self.origin) / cell + 1) / EDGE).astype(int) + 1
        whole = self.blocks * 2 ** depth
        first, last = np.where(periodic, 0, first), np.where(periodic, whole, last)
        if road:
            first[2] = max(first[2], 0)
        return np.maximum(first, 0), np.minimum(last, whole)

    def _regions(self, cuts, chosen, levels, shell, wrap, trail, boxes, periodic, road):
        """The blocks of every level but the coarsest, from the finest outwards. `chosen` marks the walls that the finest follows."""
        whole = min(cuts)                                       # the finest level that wraps the whole body
        everywhere = self.origin + (cuts[levels - 1].cells + cuts[levels - 1].low + 0.5) * self.cell
        out, child = [], None
        for depth in range(levels - 1, 0, -1):
            points = everywhere if chosen is None or depth <= whole else everywhere[np.asarray(chosen, int) > 0]
            cell, reach = self.coarse / 2 ** depth, shell if depth == levels - 1 else wrap
            asked, follow = [b for b in boxes if b.cell < 1.5 * cell], trail if depth == levels - 1 else 0
            corners = np.array([points.min(axis=0) - (reach + 4) * cell, points.max(axis=0) + (reach + 4 + np.array([follow, 0, 0])) * cell]
                               + [b.low for b in asked] + [b.high for b in asked])
            first, last = self._box(depth, corners.min(axis=0), corners.max(axis=0), periodic, road)
            if child is not None:                                   # one of its blocks more on every side of the finer level
                first = np.minimum(first, np.maximum((child.base - 1) // 2, 0))
                last = np.maximum(last, np.minimum((child.base + child.mask.shape) // 2 + 1, self.blocks * 2 ** depth))
            first, last = np.where(periodic, 0, first), np.where(periodic, self.blocks * 2 ** depth, last)
            # Tiles of half a block: near the surface, in a box, or next to the finer level.
            tiles = np.zeros(2 * (last - first), bool)
            place = ((points - self.origin) / cell + 1) / (EDGE // 2) - 2 * first
            place = np.floor(place).astype(int)
            tiles[tuple(np.where(periodic, place % tiles.shape, place).T)] = True
            pad = [(8, 8) if p else (0, 0) for p in periodic]
            away = distance_transform_edt(~np.pad(tiles, pad, mode="wrap"))
            away = away[tuple(slice(a, n - b) for (a, b), n in zip(pad, away.shape))]
            tiles = away * (EDGE // 2) <= reach + 1
            tail, left = away * (EDGE // 2) <= reach / 2 + 1, -(-follow // (EDGE // 2))
            while left > 0:                                         # drawn out downstream, twice as far each time
                step = min(left, max(1, (-(-follow // (EDGE // 2)) - left)))
                tail[step:] |= tail[:-step].copy()
                left -= step
            tiles |= tail
            for b in asked:
                ends = [np.clip(np.floor(((np.array(c) - self.origin) / cell + 1) / (EDGE // 2)).astype(int) - 2 * first, 0, tiles.shape) for c in (b.low, b.high)]
                tiles[tuple(slice(0, None) if p else slice(a, z + 1) for a, z, p in zip(*ends, periodic))] = True
            if child is not None:
                where = np.argwhere(child.mask) + child.base - 2 * first
                for c in AROUND:
                    beside = where + c
                    beside = np.where(periodic, beside % tiles.shape, beside)
                    beside = beside[((beside >= 0) & (beside < tiles.shape)).all(axis=1)]
                    tiles[tuple(beside.T)] = True
            mask = tiles.reshape(tiles.shape[0] // 2, 2, tiles.shape[1] // 2, 2, tiles.shape[2] // 2, 2).any(axis=(1, 3, 5))
            if chosen is not None and depth > whole:                # no seam may come near these walls
                shunned = everywhere[np.asarray(chosen, int) < 0]
                far = np.ones(tiles.shape, bool)
                place = np.floor(((shunned - self.origin) / cell + 1) / (EDGE // 2) - 2 * first).astype(int)
                place = place[((place >= -3) & (place < np.array(tiles.shape) + 3)).all(axis=1)]
                far = np.pad(far, 3)
                far[:] = True
                far[tuple((place + 3).T)] = False
                near = (distance_transform_edt(far) * (EDGE // 2) < shell)[3:-3, 3:-3, 3:-3] if len(place) else np.zeros(tiles.shape, bool)
                mask &= ~near.reshape(tiles.shape[0] // 2, 2, tiles.shape[1] // 2, 2, tiles.shape[2] // 2, 2).any(axis=(1, 3, 5))
            if depth == whole:                                      # what the shell encloses belongs to it
                mask |= self._enclosed(cuts[depth], first, mask.shape)
            child = Region(first, mask)
            out.append(child)
        for depth, region in zip(range(levels - 1, 0, -1), out):
            for k in np.flatnonzero(~periodic):
                held = region.base[k] + np.flatnonzero(region.mask.any(axis=tuple(a for a in range(3) if a != k)))
                if held[0] == 0 and not (road and k == 2) or held[-1] == self.blocks[k] * 2 ** depth - 1:
                    raise ValueError("A fine grid reaches the edge of the tunnel. Give it larger margins or smaller boxes.")
        return out[::-1]

    @staticmethod
    def _enclosed(cut, first, shape):
        """The blocks from block `first` on that are solid throughout."""
        at, inside = first * EDGE - 1 - cut.low, np.zeros(shape, bool)
        for x in range(shape[0]):
            a = at + (x * EDGE, 0, 0)
            if a[0] < 0 or a[0] + EDGE > cut.solid.shape[0]:
                continue
            wide = np.zeros((shape[1] * EDGE, shape[2] * EDGE), bool)
            low, high = np.maximum(a[1:], 0), np.minimum(a[1:] + wide.shape, cut.solid.shape[1:])
            wide[low[0] - a[1]:high[0] - a[1], low[1] - a[2]:high[1] - a[2]] = cut.solid[a[0]:a[0] + EDGE, low[0]:high[0], low[1]:high[1]].all(axis=0)
            inside[x] = wide.reshape(shape[1], EDGE, shape[2], EDGE).all(axis=(1, 3))
        return inside

    # --- Running ------------------------------------------------------------------------------

    @property
    def strides_per_length(self):
        return self.length / self.coarse / self.lattice_speed

    def run(self, lengths, samples_per_length=100, tally=False):
        """Let the air travel this many body lengths. With `tally` the statistics grow; the forces are always kept."""
        sample = max(1, round(self.strides_per_length / samples_per_length))
        count = max(1, round(lengths * self.strides_per_length / sample))
        spacing = sample / self.strides_per_length
        if self.sample_lengths not in (None, spacing):
            raise ValueError("Keep the same samples per length through a run.")
        self.sample_lengths = spacing
        if tally and not self.lattice.tallies:
            self._stored = [self.lattice.stored()] * 2
        spent, often = 0.0, max(1, round(0.05 / spacing))           # look at it twenty times a length, before a fault has spread
        while count:
            now = min(often, count)
            found, seconds = self.lattice.run(now * sample, sample, 1 if tally else 0, (self.about - self.origin) / self.coarse)
            self.samples = np.concatenate([self.samples, found])
            self.seconds, spent, count = self.seconds + seconds, spent + seconds, count - now
            self.winds.append((len(self.samples) * spacing, *self.wind()))
            if fault := self._fault():
                raise RuntimeError(f"The flow diverged after {len(self.samples) * spacing:.2f} lengths. {fault}")
        if tally:
            self._stored[1] = self.lattice.stored()
        return spent

    def gained(self, front, back):
        """Force that the air between two sections (m) took to speed up over the average, over the dynamic pressure, m2."""
        a, b = (int(np.floor((x - self.origin[0]) / self.coarse)) for x in (front, back))
        change = (self._stored[1] - self._stored[0]) / max(self.lattice.tallies, 1)
        inside = change[a + 1:b + 1].sum() + 0.5 * (change[a] + change[b])          # the sections lie in the middle of their cells
        return float(inside * self.coarse ** 2 / (0.5 * self.lattice_speed ** 2))

    def wind(self):
        """(speed over the wind's, Cp counted from the resting density) now, over the whole section halfway between the inlet and the body."""
        if self._gate is None:
            level, half = self.lattice.levels[0], int(0.5 * (self.body.bounds[0, 0] - self.origin[0]) / self.coarse)
            across = np.argwhere(np.ones(self.blocks[1:] * EDGE - 2, bool))
            index = level.locate(np.column_stack([np.full(len(across), half), across]))
            self._gate = self.lattice.watch(level, index[(index >= 0) & level.usable_air[index]])
        velocity, excess = self.lattice.look(self.lattice.levels[0], self._gate)
        return float(velocity[:, 0].mean()) / self.lattice_speed, float(excess.mean()) * (2 / 3) / self.lattice_speed ** 2

    def steadiness(self, lengths):
        """How the wind ahead of the body held over the last `lengths`: (speed, Cp) averaged over their first and last quarter."""
        kept = np.array([w for w in self.winds if w[0] > self.winds[-1][0] - lengths])
        few = max(1, len(kept) // 4)
        return kept[:few, 1:].mean(axis=0), kept[-few:, 1:].mean(axis=0)

    def _fault(self, most=6.0):
        """Where the air next to walls has gone wrong, in words, or None: the fastest cell that still holds numbers, and how many do not."""
        found, lost = [], 0
        for level in self.lattice.levels:
            steps = _view(level.flags, np.uint8)[level.wall_index] == 1
            speed = np.linalg.norm(_view(level.airs).reshape(-1, 4)[:level.near_count, :3], axis=1) / self.lattice_speed
            sound = np.isfinite(speed)
            lost += int((steps & ~sound).sum())
            speed = np.where(steps & sound, speed, 0)
            if len(speed) and (speed.max() >= most or (steps & ~sound).any()):
                worst = int(speed.argmax()) if speed.max() >= 1 else int(np.flatnonzero(steps & ~sound)[0])
                found.append((float(speed[worst]), level, worst))
        if not found and not lost:
            return None
        speed, level, seat = max(found, key=lambda f: f[0])
        cell = level.cells(level.wall_index[[seat]])[0] + 0.5
        place = 1e3 * (self.origin + cell * self.coarse / 2 ** level.depth)
        part = level.wall_part[seat]
        away = []
        for finer in self.lattice.levels[max(level.depth, 1):level.depth + 2]:
            filled = _view(finer.refill["write"][0], PATCH)["target"][:finer.refill["write"][1]].ravel()
            there = (finer.cells(filled[filled != NONE].astype(np.int64)) + 0.5) / 2.0 ** (finer.depth - level.depth)
            away.append(f"{np.linalg.norm(there - cell, axis=1).min():.1f} to the seam of level {finer.depth}")
        return (f"{speed:.3g} times the wind at x {place[0]:.2f}, y {place[1]:.2f}, z {place[2]:.2f} mm, level {level.depth} "
                f"({1e3 * self.coarse / 2 ** level.depth:g} mm), at the wall of {'the road' if part == ROAD else self.names[part]}; cells {', '.join(away)}. "
                f"{lost} cells at walls hold no numbers any more.")

    def reading(self, lengths=None, batches=8):
        """The Reading of the last `lengths` body lengths (all by default)."""
        count = len(self.samples) if lengths is None else min(len(self.samples), max(2 * batches, round(lengths / self.sample_lengths)))
        scale = self.coarse ** 2 / (0.5 * self.lattice_speed ** 2)
        kept = self.samples[-count:] * scale
        total = kept[:, :, :3].sum(axis=1)
        blocks = np.array([b.mean(axis=0) for b in np.array_split(total, batches)])
        error = blocks.std(axis=0, ddof=1) / batches ** 0.5
        mean, half = kept.mean(axis=0), count // 2
        return Reading(self.names, mean[:, :3], mean[:, 3:6], mean[:, 6:] * self.coarse, float(total[:, 0].mean()), float(error[0]),
                       float(total[:, 2].mean()), float(error[2]), (float(total[:half, 0].mean()), float(total[half:, 0].mean())), count * self.sample_lengths)

    def history(self):
        """(body lengths of air, drag area, lift area) of every sample, m2."""
        total = self.samples[:, :, :3].sum(axis=1) * self.coarse ** 2 / (0.5 * self.lattice_speed ** 2)
        return (np.arange(len(total)) + 1) * self.sample_lengths, total[:, 0], total[:, 2]

    # --- The air ------------------------------------------------------------------------------

    def start_from(self, other):
        """Take over the flow of another SparseTunnel round the same body, so that a finer grid settles sooner."""
        now = other.instant()

        def air(x):
            found = other.sample(self.origin + x * self.coarse, now)
            velocity, excess = found[:, :3] * self.lattice_speed / other.lattice_speed, found[:, 3] * (self.lattice_speed / other.lattice_speed) ** 2
            return np.where(np.isfinite(velocity), velocity, 0.0), np.where(np.isfinite(excess), excess, 0.0)
        self.lattice.set_state(air)

    def instant(self):
        """Velocity and density excess of every cell now, one array per level, for `sample`."""
        out = []
        for level in self.lattice.levels:
            index = np.arange(level.count * CELLS)
            parts = [np.column_stack(self.lattice.look(level, some)) for some in np.array_split(index, len(index) // 4_000_000 + 1)]
            out.append(np.concatenate(parts))
        return out

    def _means(self):
        """Averages of every cell, one array per level: velocity, excess, and the covariances ee, uu, vv, ww, uv, uw, vw.

        The products lose their means here, cell by cell. Between cells of a flow with a slope, the mean of the products
        is more than the product of the means, and a steady flow would seem to swing.
        """
        out = []
        for level in self.lattice.levels:
            parts = []
            for index in np.array_split(np.arange(level.count * CELLS), level.count // 4096 + 1):
                held = self.lattice.means(level, index, [1, 2, 3, 0, 4, 5, 6, 7, 8, 9, 10]).astype(float)
                held[:, 4:] -= held[:, [3, 0, 1, 2, 0, 0, 1]] * held[:, [3, 0, 1, 2, 1, 2, 2]]
                parts.append(held.astype(np.float32))
            out.append(np.concatenate(parts))
        return out

    def cells_round(self, points, straight=True):
        """For each level (rows, cells [n, 8], weights [n, 8]) of the points that it serves, or (rows, cells) of the nearest cells."""
        left, out = np.arange(len(points)), []
        for level in self.lattice.levels[::-1]:
            place = (points[left] - self.origin) / (self.coarse / 2 ** level.depth) - 0.5
            open_ = np.append(level.usable_air, False)
            nearest = level.locate(np.floor(place + 0.5).astype(np.int64))
            served = open_[nearest]
            rows = left[served]
            if straight:
                first = np.floor(place[served]).astype(np.int64)
                part = place[served] - first
                index = level.locate((first[:, None] + CUBE).reshape(-1, 3)).reshape(-1, 8)
                weight = np.where(CUBE[None] == 1, part[:, None], 1 - part[:, None]).prod(axis=2) * open_[index]
                out.append((level, rows, np.maximum(index, 0), (weight / weight.sum(axis=1, keepdims=True)).astype(np.float32)))
            else:
                out.append((level, rows, nearest[served]))
            left = left[~served]
        return out

    def sample(self, points, values, chunk=500_000):
        """Interpolate one array per level (`instant`, `_means`) at points in metres, nan in solids. Never reads across a wall's solid."""
        out = np.full((len(points), values[0].shape[1]), np.nan, np.float32)
        for start in range(0, len(points), chunk):
            for level, rows, index, weight in self.cells_round(points[start:start + chunk]):
                out[start + rows] = np.einsum("nk,nkj->nj", weight, values[level.depth][index])
        return out

    def _reference(self, values):
        """Density excess of the air coming in, from which pressure counts."""
        level = self.lattice.levels[0]
        across = np.argwhere(np.ones(self.blocks[1:] * EDGE - 4, bool)) + 1
        index = level.locate(np.column_stack([np.full(len(across), 1), across]))
        return float(values[0][index[index >= 0], 3].mean())

    def resting(self):
        """Cp of the air coming in, counted from the resting density: what the Cp of a Field and of the Skin leave out."""
        return self._reference(self._first_means()) * (2 / 3) / self.lattice_speed ** 2

    def field(self, low, high, cell, now=False):
        """The Field on a uniform box: averages with their fluctuations, or the present instant."""
        low = np.asarray(low, float)
        shape = tuple(np.round((np.asarray(high) - low) / cell).astype(int))
        values = self.instant() if now else self._means()
        u, reference = self.lattice_speed, self._reference(values)
        count, out = values[0].shape[1], []
        across = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * cell for n in shape[1:]], indexing="ij"), axis=-1).reshape(-1, 2)
        for x in np.array_split(np.arange(shape[0]), max(1, np.prod(shape) // 1_000_000)):
            points = low + np.column_stack([np.repeat((x + 0.5) * cell, len(across)), np.tile(across, (len(x), 1))])
            out.append(self.sample(points, values).reshape(len(x), *shape[1:], count))
        out = np.concatenate(out)
        field = Field(low, cell, out[..., :3] / u, (out[..., 3] - reference) * (2 / 3) / u ** 2, np.isnan(out[..., 0]))
        if not now:
            field.stresses = out[..., 5:] / u ** 2
            field.rms = np.sqrt(np.maximum(field.stresses[..., :3].sum(axis=-1), 0))
            field.pressure_rms = np.sqrt(np.maximum(out[..., 4], 0)) * (2 / 3) / u ** 2
        return field

    def camera(self, low, high, cell):
        """A function that takes the air of a uniform box now, each point from the cell it lies in, and returns another that makes the
        Field of it. Taking is quick; the making may go on while the next steps are flown."""
        low = np.asarray(low, float)
        shape = tuple(np.round((np.asarray(high) - low) / cell).astype(int))
        points = low + (np.stack(np.unravel_index(np.arange(np.prod(shape)), shape), axis=1) + 0.5) * cell
        seen = [(level, rows, self.lattice.watch(level, index)) for level, rows, index in self.cells_round(points, straight=False) if len(rows)]
        first = self.lattice.levels[0]
        across = np.argwhere(np.ones(self.blocks[1:] * EDGE - 4, bool)) + 1
        inlet = first.locate(np.column_stack([np.full(len(across), 1), across]))
        inlet = self.lattice.watch(first, inlet[inlet >= 0])

        def take():
            taken = [(rows, *self.lattice.look(level, watched)) for level, rows, watched in seen]
            reference = float(self.lattice.look(first, inlet)[1].mean())

            def make():
                air = np.full((len(points), 4), np.nan, np.float32)
                for rows, velocity, excess in taken:
                    air[rows, :3], air[rows, 3] = velocity / self.lattice_speed, excess
                air = air.reshape(*shape, 4)
                return Field(low, cell, air[..., :3], (air[..., 3] - reference) * (2 / 3) / self.lattice_speed ** 2, np.isnan(air[..., 0]))
            return make
        return take

    def skin(self):
        """The surface.Skin: what the air has done to the walls since the statistics began."""
        rows, dynamic, reference = [], 0.5 * self.lattice_speed ** 2, self._reference(self._first_means())
        for level in self.lattice.levels:
            own = np.flatnonzero((level.wall_part != ROAD) & level.usable_air[level.wall_index])
            if not level.touches:
                continue
            cell = self.coarse / 2 ** level.depth
            sums = _view(level.skin_sum).reshape(-1, 6)[own] / max(self.lattice.tallies, 1)
            whole = _view(level.whole).reshape(-1, 6)[own] / (max(self.lattice.weighed, 1) * 2.0 ** level.depth) * cell ** 2 / dynamic
            normal = level.wall_normal[own].astype(float)
            mean = self.lattice.means(level, level.wall_index[own], [1, 2, 3, 5, 8, 9, 8, 6, 10, 9, 10, 7]).astype(float)
            gust = -np.einsum("nij,nj->ni", mean[:, 3:].reshape(-1, 3, 3) - mean[:, :3, None] * mean[:, None, :3], normal)
            gust -= np.einsum("ni,ni->n", gust, normal)[:, None] * normal
            slope = sums[:, 2:5] / dynamic
            rows.append((self.origin + level.wall_foot[own] * cell, normal, level.wall_part[own], level.wall_distance[own] * cell,
                         (sums[:, 0] - reference) / 3 / dynamic, np.sqrt(np.maximum(sums[:, 1] - sums[:, 0] ** 2, 0)) / 3 / dynamic,
                         level.wall_area[own] * cell ** 2, whole[:, :3], slope + gust / dynamic, slope, np.full(len(own), cell)))
        columns = [np.concatenate(c) for c in zip(*rows)]
        return surface.Skin(*columns, self.reynolds / self.length)

    def section(self, x):
        """Mean over the whole cross-section through the coarsest cells at x (m): (mass flow, axial momentum flow with the pressure,
        both over rho U^2 / 2, m2, the first times U; mean Cp counted from the resting density), or None where a finer grid cuts it."""
        level, periodic = self.lattice.levels[0], self.lattice.periodic
        ends = self.blocks[1:] * EDGE
        across = [np.arange(-1, n - 1) if p else np.arange(0, n - 2) for n, p in zip(ends, periodic[1:])]
        y, z = np.meshgrid(*across, indexing="ij")
        index = level.locate(np.column_stack([np.full(y.size, int(np.floor((x - self.origin[0]) / self.coarse))), y.ravel(), z.ravel()]))
        if (index < 0).any() or not level.usable_air[index].all():
            return None
        excess, speed, square = self.lattice.means(level, index, [0, 1, 5]).astype(float).T
        unit = self.coarse ** 2 / (0.5 * self.lattice_speed ** 2)
        return (float(((1 + excess) * speed).sum() * unit * self.lattice_speed), float((excess / 3 + (1 + excess) * square).sum() * unit),
                float(excess.mean() * (2 / 3) / self.lattice_speed ** 2))

    def road_force(self, low, high):
        """Drag of the road between two places along x since the statistics began, over the dynamic pressure, m2."""
        total = 0.0
        for level in self.lattice.levels:
            cell = self.coarse / 2 ** level.depth
            x = self.origin[0] + level.wall_foot[:, 0] * cell
            own = np.flatnonzero(level.usable_air[level.wall_index] & (x > low) & (x < high))
            push = np.where(level.wall_part[own] == ROAD, _view(level.whole).reshape(-1, 6)[own, 0], _view(level.tread).reshape(-1, 2)[own, 1]).sum(dtype=float)
            total += push / (max(self.lattice.weighed, 1) * 2.0 ** level.depth) * cell ** 2 / (0.5 * self.lattice_speed ** 2)
        return total

    def _first_means(self):
        level = self.lattice.levels[0]
        return [self.lattice.means(level, np.arange(level.count * CELLS), [1, 2, 3, 0])]

    # --- Checkpoint ---------------------------------------------------------------------------

    def save(self, folder):
        self.lattice.save(folder)
        np.savez(Path(folder) / "tunnel.npz", samples=self.samples, spacing=self.sample_lengths or 0.0, seconds=self.seconds, stored=np.array(self._stored))

    def restore(self, folder):
        """Go on from a checkpoint. The tunnel must have been made with the same body and settings."""
        self.lattice.restore(folder)
        with np.load(Path(folder) / "tunnel.npz") as held:
            self.samples, self.sample_lengths, self.seconds = held["samples"], float(held["spacing"]) or None, float(held["seconds"])
            self._stored = list(held["stored"])


def axle_loads(reading, front, rear):
    """(front, rear) downforce over the dynamic pressure, m2, from a Reading whose moments are about the road under the front axle.

    The drag is taken to act against the road at z = 0, as on a car held at a steady speed by its wheels.
    """
    lift, moment = reading.area[:, 2].sum(), reading.volume[:, 1].sum()
    back = moment / (rear - front)
    return float(-lift - back), float(back)
