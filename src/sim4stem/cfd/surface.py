# © 2026 Ermis Tatsis. All rights reserved.
"""Where the walls are between the cells of a grid, straight from triangles, and what the air does to them.

    links       the 13 bundles of lattice lines (3 axes, 6 face and 4 space diagonals) are drawn through the
                mesh. A shear with whole numbers turns each bundle into columns, so one rule for ties serves
                all. Where a triangle cuts the link between two cells, that is where the wall stands
    inside      a cell is solid where the windings along at least two axes say so; a hole in the CAD spoils
                single columns of one axis only. Air that nothing connects to the outside counts as solid
    thin walls  a link that is cut although both its ends are in air is a wall on both sides. So a trailing
                edge or a sheet thinner than a cell stays closed and stays in its place
    thin gaps   a gap is open where a cell's centre lies in it and closed elsewhere
    contact     between a rolling wheel and the road the last `gap` is filled with cells at rest, and at least two
                cells: in a wedge one cell high the two moving walls drive the pressure to 12 times the wind's

Pressure and friction on the surface come from the cells at the wall (sparse.metal): nothing is read across it.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..geometry.measure import expand
from ..geometry.mesh import Mesh
from .lattice import DIRECTIONS

ROAD = 63               # the part number of the road
NUDGE = np.array([1.1e-4, 1.7e-4, 2.3e-4])     # cells; CAD in round millimetres puts whole faces through cell centres
LEAST = 0.1             # smallest share of a link that lies in the air: closer walls are barely damped, and diverge


@dataclass(frozen=True)
class Part:
    """A named piece of the body. It may spin in place: u = rotation x (r - centre)."""

    name: str
    rotation: tuple = (0.0, 0.0, 0.0)       # rad/s
    centre: tuple = (0.0, 0.0, 0.0)         # m


@dataclass(frozen=True)
class Contact:
    """Where a wheel stands on the road z = 0: the air under its tread is filled where the tread is less than `gap` above the road."""

    x: float
    radius: float
    low: float                              # m, extent of the tread along y
    high: float
    part: int

    def mask(self, x, y, z, gap):
        reach = np.sqrt(max(2 * self.radius * gap - gap ** 2, 0.0))
        rise = self.radius - np.sqrt(np.maximum(self.radius ** 2 - (x - self.x) ** 2, 0))
        return (np.abs(x - self.x) < reach) & (y > self.low) & (y < self.high) & (z > 0) & (z < rise)


@dataclass(frozen=True)
class Plug:
    """A bore that is filled: a cylinder along x."""

    start: float
    end: float
    y: float
    z: float
    radius: float
    part: int

    def mask(self, x, y, z, gap):
        return (x > self.start) & (x < self.end) & ((y - self.y) ** 2 + (z - self.z) ** 2 < self.radius ** 2)


class Body:
    """Triangles in metres; `mesh.labels` number the `parts`. `fills` are Contacts and Plugs.

    Under a wheel the wedge is closed where it is lower than `gap` metres or `least` cells, whichever is more.
    """

    def __init__(self, mesh, parts=(Part("body"),), fills=(), gap=0.25e-3, least=2):
        if len(parts) >= ROAD:
            raise ValueError(f"At most {ROAD - 1} parts.")
        self.mesh, self.parts, self.fills, self.gap, self.least = mesh, tuple(parts), tuple(fills), gap, least
        self.bounds = np.array(mesh.bounds)
        self.length = float(np.ptp(self.bounds[:, 0]))

    @cached_property
    def frontal_area(self):
        """Shadow of the body along x, m2, from columns a thousandth of its width apart."""
        cell = np.ptp(self.bounds, axis=0)[1:].max() / 1000
        place = (self.mesh.vertices[:, [1, 2, 0]] - self.bounds[0][[1, 2, 0]]) / cell - 0.5
        shape = tuple(np.ceil(np.ptp(self.bounds, axis=0)[1:] / cell).astype(int) + 1)
        seen = np.zeros(shape, bool)
        for i, j, _, _, _ in _crossings(place, self.mesh.faces):
            kept = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1])
            seen[i[kept], j[kept]] = True
        return float(seen.sum()) * cell ** 2


def car_body(geometry, speed, gap=0.25e-3, least=2):
    """The Body of a CarGeometry with its cartridge in place, its wheels rolling at `speed` and its chamber filled.

    A body of a wheel that touches the car and not the part that rolls, such as a cover on the end of an axle, stands still.
    """
    names = list(dict.fromkeys(b.name for b in geometry.bodies))
    mesh, spins, fills = _joined(geometry.bodies, names), {}, []
    for wheel in geometry.wheels:
        tread = np.concatenate([b.mesh.vertices[np.hypot(*(b.mesh.vertices - wheel.centre)[:, [0, 2]].T) > wheel.radius - 5e-5] for b in wheel.bodies])
        fills.append(Contact(float(wheel.centre[0]), wheel.radius, tread[:, 1].min(), tread[:, 1].max(), len(names)))
        for body in _turning(wheel, [b for b in geometry.bodies if all(b.name != w.name for v in geometry.wheels for w in v.bodies)]):
            # the side towards the road moves downstream with it
            spins[body.name] = Part(body.name, (0.0, -speed / wheel.radius, 0.0), tuple(wheel.centre))
    parts = [spins.get(name, Part(name)) for name in names] + [Part("contact")]
    if geometry.chamber:
        c = geometry.chamber
        fills.append(Plug(float(c.closed[0]), float(c.opening[0]), float(c.closed[1]), float(c.closed[2]), c.diameter / 2, 0))
    return Body(mesh, parts, fills, gap, least)


def _turning(wheel, fixed, touch=5e-5):
    """The bodies of a wheel that turn: the one that rolls on the road, and the others but for those that touch only the fixed bodies.

    Two bodies touch where a corner of one lies within `touch` metres of a corner of the other.
    """
    def touches(one, others):
        low, high = (f(one, axis=0) for f in (np.min, np.max))
        near = [o[((o > low - touch) & (o < high + touch)).all(axis=1)] for o in others]
        near = np.concatenate(near) if near else np.zeros((0, 3))
        return len(near) > 0 and bool((cKDTree(near).query(one, distance_upper_bound=touch)[0] < touch).any())
    corners = [body.mesh.vertices for body in wheel.bodies]
    rolls = int(np.argmax([np.hypot(*(c - wheel.centre)[:, [0, 2]].T).max() for c in corners]))
    return [body for k, body in enumerate(wheel.bodies)
            if k == rolls or touches(corners[k], [corners[rolls]]) or not touches(corners[k], [b.mesh.vertices for b in fixed])]


def _joined(bodies, names):
    counts = np.cumsum([0] + [len(b.mesh.vertices) for b in bodies])
    return Mesh(np.concatenate([b.mesh.vertices for b in bodies]), np.concatenate([b.mesh.faces + n for b, n in zip(bodies, counts)]),
                np.concatenate([np.full(len(b.mesh.faces), names.index(b.name)) for b in bodies]), tuple(names))


# --- lattice lines through triangles --------------------------------------------------------------

def _crossings(place, faces, chunk=1_000_000):
    """Where the columns (i, j) = whole numbers of the first two axes meet the faces: (i, j, level, side, face).

    `side` is +1 where the face looks up the third axis. A column through an edge meets exactly one of its two faces.
    """
    for start in range(0, len(faces), chunk):
        own = faces[start:start + chunk]
        met = np.ones(len(own), bool)           # most faces of a fine mesh lie between the columns
        for k in (0, 1):
            a, b, c = (place[own[:, n], k] for n in range(3))
            met &= np.ceil(np.minimum(np.minimum(a, b), c)) <= np.floor(np.maximum(np.maximum(a, b), c))
        met = np.flatnonzero(met)
        own = own[met]
        corners = place[own]
        low = np.ceil(corners[:, :, :2].min(axis=1)).astype(np.int64)
        high = np.floor(corners[:, :, :2].max(axis=1)).astype(np.int64) + 1
        work = np.arange(len(own))
        batch = np.cumsum((high - low).prod(axis=1)) // (4 * chunk)
        for part in np.split(work, np.flatnonzero(np.diff(batch)) + 1):
            row, i = expand(low[part, 0], high[part, 0])
            again, j = expand(low[part[row], 1], high[part[row], 1])
            face, i = part[row[again]], i[again]
            weights, sides = np.zeros((len(face), 3)), np.zeros((len(face), 3), np.int8)
            for k in range(3):
                a, b = own[face, (k + 1) % 3], own[face, (k + 2) % 3]
                swap = a > b                    # both faces of an edge see it from the same end
                a, b = np.where(swap, b, a), np.where(swap, a, b)
                du, dv = place[b, 0] - place[a, 0], place[b, 1] - place[a, 1]
                value = du * (j - place[a, 1]) - dv * (i - place[a, 0])
                side = np.sign(value)
                side = np.where(side == 0, np.where(dv != 0, -np.sign(dv), np.sign(du)), side)
                weights[:, k], sides[:, k] = np.where(swap, -value, value), np.where(swap, -side, side)
            hit = np.abs(sides.sum(axis=1)) == 3
            weights, face = weights[hit], face[hit]
            level = (weights * corners[face, :, 2]).sum(axis=1) / weights.sum(axis=1)
            yield i[hit], j[hit], level, sides[hit, 0], met[face] + start


def _links_cut(place, faces, c):
    """Every link in the direction c that a face cuts: (cell it starts at [n, 3], share up to the face, side, face)."""
    axis = int(np.flatnonzero(c)[0])                        # its component of c is +1
    one, two = (axis + 1) % 3, (axis + 2) % 3
    turned = np.stack([place[:, one] - c[one] * place[:, axis], place[:, two] - c[two] * place[:, axis], place[:, axis]], axis=1)
    found = []
    for i, j, level, side, face in _crossings(turned, faces):
        k = np.floor(level).astype(np.int64)
        cell = np.empty((len(i), 3), np.int32)
        cell[:, axis], cell[:, one], cell[:, two] = k, i + c[one] * k, j + c[two] * k
        found.append((cell, (level - k).astype(np.float32), side, face.astype(np.int32)))
    if not found:
        return np.zeros((0, 3), np.int32), np.zeros(0, np.float32), np.zeros(0, np.int8), np.zeros(0, np.int32)
    return tuple(np.concatenate(part) for part in zip(*found))


# --- the walls on one grid ------------------------------------------------------------------------

@dataclass
class Cut:
    """A Body on a grid: cell (i, j, k) of `solid` is cell low + (i, j, k) of the grid.

    One row per link that ends at a wall, ordered by cell and direction, and one per cell that has any.
    """

    low: np.ndarray
    solid: np.ndarray           # bool, dense
    cells: np.ndarray           # (m, 3), index into `solid`, of the air at a wall
    first: np.ndarray           # (m + 1,), the links of each
    q: np.ndarray               # direction of each link
    share: np.ndarray           # of the link that lies in the air
    part: np.ndarray            # the wall's, per link
    normal: np.ndarray          # (n, 3), towards the air
    distance: np.ndarray        # (m,), cells to the nearest wall ...
    towards: np.ndarray         # (m, 3), ... its normal ...
    owner: np.ndarray           # (m,), ... and its part
    thin: np.ndarray            # (m,), whether air lies behind one of the walls

    def only(self, kept):
        """The same without the other wall cells."""
        links = np.repeat(kept, np.diff(self.first))
        return Cut(self.low, self.solid, self.cells[kept], np.append(0, np.cumsum(np.diff(self.first)[kept])), self.q[links], self.share[links],
                   self.part[links], self.normal[links], self.distance[kept], self.towards[kept], self.owner[kept], self.thin[kept])


def cut(body, origin, cell, low, shape, periodic=(False,) * 3, road=False):
    """The Cut of a body on the box of `shape` cells from cell `low` on; cell a has its centre at origin + (a + 1/2) cell."""
    low, shape = np.asarray(low), tuple(int(n) for n in shape)
    mesh = body.mesh
    place = (mesh.vertices - origin) / cell - 0.5 - low + NUDGE       # so that no link meets a face at its end
    vectors = mesh.area_vectors
    size = np.linalg.norm(vectors, axis=1)
    faces = np.flatnonzero(size > 0)
    normals = (vectors[faces] / size[faces, None]).astype(np.float32)
    del vectors
    held = {q: _links_cut(place, mesh.faces[faces], DIRECTIONS[q]) for q in (22, 16, 14)}
    solid, filled = _inside(held, shape), []
    axes = [origin[k] + (low[k] + np.arange(shape[k]) + 0.5) * cell for k in range(3)]
    if road:
        solid[:, :, axes[2] < 0] = True
    for fill in body.fills:
        mask = fill.mask(*np.meshgrid(*axes, indexing="ij", sparse=True), max(body.gap, body.least * cell)) & ~solid
        filled.append((np.flatnonzero(mask), fill.part))
        solid |= mask
    edge = np.flatnonzero(solid & ~_all_round(solid, periodic, road))
    edge = np.stack(np.unravel_index(edge, shape), axis=1)
    if road:                                                # the grid itself knows the road (sparse.py)
        edge = edge[axes[2][edge[:, 2]] > 0]
    rows = []
    for q in range(14, 27):
        links = held.pop(q) if q in held else _links_cut(place, mesh.faces[faces], DIRECTIONS[q])
        rows += _both_ends(q, links, solid, edge, periodic, normals, mesh.labels[faces], filled)
    found = _ordered(low, solid, *(np.concatenate(part) for part in zip(*rows)))
    return found.only(_shut_in(found, periodic)) if len(found.cells) else found


def _inside(held, shape):
    """Solid cells, by the majority of the windings along x, y and z in the columns that are sound."""
    votes = np.zeros(shape, np.int8)
    for q, (cells, _, side, _) in held.items():
        axis = int(np.flatnonzero(DIRECTIONS[q])[0])
        after = cells.astype(np.int64)
        after[:, axis] = np.maximum(after[:, axis] + 1, 0)
        kept = np.all([(after[:, k] >= 0) & (after[:, k] < shape[k]) for k in range(3) if k != axis], axis=0)
        after, side = after[kept], side[kept]
        across = tuple(after[:, k] for k in range(3) if k != axis)
        net = np.zeros([shape[k] for k in range(3) if k != axis], np.int32)
        np.add.at(net, across, side)
        steps = np.zeros(shape, np.int8)
        before = after[:, axis] < shape[axis]
        np.add.at(steps, tuple(after[before].T), -side[before])
        np.cumsum(steps, axis=axis, out=steps)
        votes += np.where(steps != 0, np.int8(1), np.int8(-1)) * np.expand_dims((net == 0).astype(np.int8), axis)
    return votes > 0


class _Air:
    """The air of a box in groups of cells that hang together through faces. `blocked` cells are none of it."""

    EDGE = 8

    def __init__(self, blocked, periodic):
        edge, self.shape = self.EDGE, blocked.shape
        tiles = np.pad(blocked, [(0, -n % edge) for n in blocked.shape], constant_values=True)
        count = [n // edge for n in tiles.shape]
        tiles = tiles.reshape(count[0], edge, count[1], edge, count[2], edge).transpose(0, 2, 4, 1, 3, 5)
        some, every = tiles.any(axis=(3, 4, 5)), tiles.all(axis=(3, 4, 5))
        self.mixed, self.clear = np.argwhere(some & ~every), np.argwhere(~some)
        within = np.zeros((3, 3, 3, 3), bool)               # neighbours in the same tile only
        within[1, 1, 1], within[1, :, 1, 1], within[1, 1, :, 1], within[1, 1, 1, :] = True, True, True, True
        self.names, self.number = label(~tiles[tuple(self.mixed.T)], within) if len(self.mixed) else (np.zeros((1, edge, edge, edge), np.int32), 0)
        self.whole, self.index = np.zeros(count, np.int32), np.full(count, -1, np.int32)
        self.whole[tuple(self.clear.T)] = self.number + 1 + np.arange(len(self.clear))
        self.index[tuple(self.mixed.T)] = np.arange(len(self.mixed))
        pairs = [np.zeros((0, 2), np.int64)]
        for axis in range(3):
            here = np.argwhere(~every & ~np.roll(every, -1, axis))
            here = here[periodic[axis] | (here[:, axis] < count[axis] - 1)]
            for some_here in np.array_split(here, len(here) // 100_000 + 1):
                a, b = self._side(some_here, axis, -1), self._side((some_here + np.eye(3, dtype=int)[axis]) % count, axis, 0)
                joined = (a > 0) & (b > 0)
                pairs.append(np.unique(np.stack([a[joined], b[joined]], axis=1), axis=0))
        total = self.number + 1 + len(self.clear)
        self.group = _components(np.concatenate(pairs), total)
        size = np.concatenate([np.bincount(self.names.ravel(), minlength=self.number + 1), np.full(len(self.clear), edge ** 3)])
        size[0] = 0                                         # name 0 is what is blocked
        self.size = np.bincount(self.group, size)

    def _side(self, at, axis, end):
        own = np.repeat(self.whole[tuple(at.T)][:, None], self.EDGE ** 2, axis=1)
        has = self.index[tuple(at.T)]
        own[has >= 0] = np.take(self.names[has[has >= 0]], end, axis=axis + 1).reshape(-1, self.EDGE ** 2)
        return own

    def at(self, cells):
        """The group of each cell; the cells must be air."""
        tile, inside = tuple((cells // self.EDGE).T), tuple((cells % self.EDGE).T)
        return self.group[np.where(self.whole[tile] > 0, self.whole[tile], self.names[(self.index[tile], *inside)])]

    def fill(self, solid, lost):
        """Make solid the groups marked in `lost`."""
        shut = lost[self.group]
        shut[0] = False
        owner, x, y, z = np.nonzero(shut[self.names])
        if len(self.mixed):
            solid[tuple((self.mixed[owner] * self.EDGE + np.stack([x, y, z], axis=1)).T)] = True
        for tile in self.clear[shut[self.number + 1:]] * self.EDGE:
            solid[tuple(slice(a, a + self.EDGE) for a in tile)] = True


def _components(pairs, count):
    return connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (count, count)), directed=False)[1]


def _shut_in(cut, periodic):
    """Make solid all air that is shut in, by solids or by walls thinner than a cell. Returns the wall cells that are left.

    It holds no flow, and beside a sliding wall its pressure would drift until the run diverges.

    Two cells hang together if no wall cuts one of the 26 links between them.
    """
    shape, count = np.array(cut.solid.shape), len(cut.cells)
    blocked = cut.solid.copy()
    blocked[tuple(cut.cells.T)] = True
    air = _Air(blocked, periodic)
    del blocked
    walled = np.zeros((count, 27), bool)
    walled[np.repeat(np.arange(count), np.diff(cut.first)), cut.q] = True
    flat, first, pairs = np.ravel_multi_index(cut.cells.T, cut.solid.shape), len(air.size), []
    for q in range(27):
        own = np.flatnonzero(~walled[:, q]) if q != 13 else np.zeros(0, int)
        beside, kept = _flat(cut.cells[own] + DIRECTIONS[q], shape, periodic)
        own, beside = own[kept], beside[kept]
        air_there = ~cut.solid.ravel()[beside]
        own, beside = own[air_there], beside[air_there]
        seat = np.minimum(np.searchsorted(flat, beside), count - 1)
        wall = flat[seat] == beside
        there = np.empty(len(own), np.int64)
        there[wall] = first + seat[wall]
        there[~wall] = air.at(np.stack(np.unravel_index(beside[~wall], cut.solid.shape), axis=1))
        pairs.append(np.unique(np.stack([first + own, there], axis=1), axis=0))
    joined = _components(np.concatenate(pairs), first + count)
    outside = np.bincount(joined, np.append(air.size, np.ones(count))).argmax()
    air.fill(cut.solid, joined[:first] != outside)
    kept = joined[first:] == outside
    cut.solid[tuple(cut.cells[~kept].T)] = True
    return kept


def _all_round(solid, periodic, road):
    """Whether a solid cell and its 26 neighbours are all solid. Beyond the box is air, but for the road and periodic axes."""
    deep = solid
    for axis in range(3):
        up = np.roll(deep, -1, axis)
        down = np.roll(deep, 1, axis)
        if not periodic[axis]:
            np.moveaxis(up, axis, 0)[-1] = False
            np.moveaxis(down, axis, 0)[0] = road and axis == 2
        deep = deep & up
        deep &= down
    return deep


def _both_ends(q, links, solid, edge, periodic, normals, labels, filled):
    """The rows (cell, q, share, part, normal, thin) of the air at both ends of the links along q and 26 - q."""
    c, shape, rows = DIRECTIONS[q], np.array(solid.shape), []
    cells, share, _, face = links
    for way, start, part_of_link in ((q, cells, share), (26 - q, cells + c, 1 - share)):
        ahead = DIRECTIONS[way]
        flat, kept = _flat(start, shape, periodic)
        kept[kept] = ~solid.ravel()[flat[kept]]
        flat, near, own = flat[kept], part_of_link[kept], face[kept]
        order = np.lexsort((near, flat))
        order = order[np.unique(flat[order], return_index=True)[1]]
        flat, near, own = flat[order], near[order], own[order]
        normal = normals[own]
        normal = np.where((normal @ ahead)[:, None] > 0, -normal, normal)
        beyond, exists = _flat(np.stack(np.unravel_index(flat, shape), axis=1) + ahead, shape, periodic)
        exists[exists] = ~solid.ravel()[beyond[exists]]
        rows.append((flat, np.full(len(flat), way, np.uint8), near, labels[own].astype(np.int16), normal, exists))
        # Solid cells that no face hides from the air: fills, and cells that rounding put on the other side.
        air, inside = _flat(edge - ahead, shape, periodic)
        inside[inside] = ~solid.ravel()[air[inside]]
        air, behind = air[inside], np.ravel_multi_index(edge[inside].T, tuple(shape))
        bare = ~np.isin(air, flat)
        air, behind = air[bare], behind[bare]
        part = np.full(len(air), -1, np.int16)
        for held, number in filled:
            part[np.isin(behind, held)] = number
        rows.append((air, np.full(len(air), way, np.uint8), np.full(len(air), 0.5, np.float32), part,
                     np.tile((-ahead / np.linalg.norm(ahead)).astype(np.float32), (len(air), 1)), np.zeros(len(air), bool)))
    return rows


def _flat(cells, shape, periodic):
    """(index of the cells in a dense array, whether they lie in it)."""
    cells = np.where(periodic, cells % shape, cells).astype(np.int64)
    kept = ((cells >= 0) & (cells < shape)).all(axis=1)
    return (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2], kept


def _ordered(low, solid, flat, q, share, part, normal, thin):
    order = np.argsort(flat * 27 + q, kind="stable")
    flat, q, share, part, normal, thin = (a[order] for a in (flat, q, share, part, normal, thin))
    share = np.clip(share, LEAST, 1 - 1e-5)
    starts = np.flatnonzero(np.diff(flat, prepend=-1))
    first = np.append(starts, len(flat))
    owner = np.repeat(np.arange(len(starts)), np.diff(first))
    away = share * np.abs((normal * DIRECTIONS[q]).sum(axis=1))         # to the plane of the face that the link meets
    closest = np.lexsort((share * np.linalg.norm(DIRECTIONS[q], axis=1) + 10.0 * (part < 0), owner))[starts]
    part = np.where(part < 0, np.maximum(part[closest], 0)[owner], part)
    return Cut(low, solid, np.stack(np.unravel_index(flat[starts], solid.shape), axis=1), first, q, share.astype(np.float32), part, normal,
               away[closest].astype(np.float32), normal[closest], part[closest], np.logical_or.reduceat(thin, starts) if len(starts) else thin)


# --- what the air does to the surface --------------------------------------------------------------

@dataclass
class Skin:
    """What the cells at the walls know of the surface, in SI units and coefficients; one row per cell.

    Friction is read at the cell: the slope of the mean speed there, and what the gusts carry towards the wall
    (-u'v'), which the slope alone misses where the first cell lies in the turbulent part of the layer. The links know
    the whole force exactly, but not how to split it: on an edge thinner than a cell they take pressure for friction.
    """

    foot: np.ndarray            # m, the point of the wall nearest to the cell
    normal: np.ndarray
    part: np.ndarray
    distance: np.ndarray        # m, of the cell's centre from the wall
    cp: np.ndarray
    cp_rms: np.ndarray
    area: np.ndarray            # m2, of the wall that the cell answers for
    push: np.ndarray            # (n, 3), m2, whole force of the links on the wall over the dynamic pressure
    friction: np.ndarray        # (n, 3), wall shear stress over the dynamic pressure ...
    slope: np.ndarray           # (n, 3), ... and the part of it from the slope of the mean speed
    cell: np.ndarray            # m, of the grid that the cell belongs to
    per_metre: float            # Reynolds number of a metre

    def by_part(self, count):
        """([part, 3] whole force, [part, 3] of it friction), over the dynamic pressure, m2."""
        return tuple(np.stack([np.bincount(self.part, values[:, k], count) for k in range(3)], axis=1)
                     for values in (self.push, self.friction * self.area[:, None]))

    def onto(self, points, normals, part=None, reach=2.5, count=8, touch=1.2):
        """{"cp", "cp_rms", "friction", "slope", "yplus"} at points of the surface, nan where no air touches it.

        Air touches a point if the foot of some cell lies within `touch` cells of it: on a bare wall one always does. The
        means below reach further, and without this a wall shut in beside an open one would borrow its values.

        Each is the mean over the nearest cells whose wall faces the same way, closer ones counting more. `part`
        keeps the parts apart, so that a wheel does not take the friction of the body beside it. y+ is that of a
        cell's centre half a cell from the wall.
        """
        size = float(self.cell.max())
        away, near = cKDTree(self.foot).query(points, k=count, distance_upper_bound=reach * size, workers=-1)
        found = np.isfinite(away)
        near = np.where(found, near, 0)
        alike = np.einsum("nki,ni->nk", self.normal[near], normals)
        away = np.where(found, away, 0) / self.cell[near]
        weight = np.where(found & (alike > 0.3) & (away < reach), alike / (away ** 2 + 0.35 ** 2), 0)
        if part is not None:
            weight = weight * (self.part[near] == np.asarray(part)[:, None])
        weight = np.where((np.where(weight > 0, away, np.inf).min(axis=1) < touch)[:, None], weight, 0)
        total = weight.sum(axis=1)
        weight = weight / np.where(total > 0, total, np.nan)[:, None]
        out = {name: np.einsum("nk,nk...->n...", weight, getattr(self, name)[near]) for name in ("cp", "cp_rms", "friction", "slope", "cell")}
        out["yplus"] = 0.5 * out.pop("cell") * self.per_metre * np.sqrt(np.linalg.norm(out["friction"], axis=1) / 2)
        return {name: values.astype(np.float32) for name, values in out.items()}

    @cached_property
    def yplus(self):
        return 0.5 * self.cell * self.per_metre * np.sqrt(np.linalg.norm(self.friction, axis=1) / 2)


def corner_parts(faces, part, count):
    """One part for each corner of a mesh whose parts share no corners."""
    own = np.zeros(count, np.int64)
    own[faces.ravel()] = np.repeat(part, 3)
    return own


def corner_normals(vertices, faces):
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    face = np.cross(b - a, c - a)
    total = np.stack([np.bincount(faces.ravel(), np.repeat(face[:, k], 3), len(vertices)) for k in range(3)], axis=1)
    return total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]


def summed(vertices, faces, cp, friction):
    """(pressure, friction) force of the maps over the dynamic pressure, one row per face, m2: a check on the solver's own sums."""
    a, b, c = np.moveaxis(vertices[faces].astype(float), 1, 0)
    vector = np.cross(b - a, c - a) / 2
    size = np.linalg.norm(vector, axis=1)
    return -np.nan_to_num(cp[faces]).mean(axis=1)[:, None] * vector, np.nan_to_num(friction[faces]).mean(axis=1) * size[:, None]


def built_up(x, push, low, high, count=200):
    """(stations, force ahead of each) of a force along the length: where the drag arises."""
    stations = np.linspace(low, high, count + 1)
    place = np.clip(np.searchsorted(stations, x, side="right"), 1, count)
    gain = np.stack([np.bincount(place, push[:, k], count + 1) for k in range(push.shape[1])], axis=1)
    return stations, np.cumsum(gain, axis=0)
