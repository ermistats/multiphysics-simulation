# © 2026 Ermis Tatsis. All rights reserved.
"""Streamlines: the paths dx/ds = u / |u| through a frozen field, traced with fourth-order Runge-Kutta steps.

The step is a length and not a time, so that slow air is followed as finely as fast air. A line ends where it
leaves the box, meets a wall, or comes to rest. In a mean field a streamline is the way the air goes on
average and not the way of one parcel.
"""

import numpy as np

SLOW = 0.02             # / U; below this a direction means nothing


def sampler(box):
    """points [n, 3] in m -> (velocity / U [n, 3], in the air), trilinear between cell centres."""
    velocity, solid = box.velocity.reshape(-1, 3), box.solid.ravel()
    shape = np.array(box.solid.shape)
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    corners = [np.array([(k >> 2) & 1, (k >> 1) & 1, k & 1]) for k in range(8)]

    def sample(points):
        place = (points - box.low) / box.cell - 0.5
        inside = np.all((place > -0.5) & (place < shape - 0.5), axis=1)
        place = np.clip(place, 0, shape - 1.001)
        first = place.astype(np.int64)
        share = place - first
        index = first @ stride
        total, held = np.zeros((len(points), 3)), np.zeros(len(points))
        for corner in corners:
            weight = np.prod(np.where(corner, share, 1 - share), axis=1)
            at = index + corner @ stride
            total += weight[:, None] * velocity[at]
            held += weight * solid[at]
        return total, inside & (held < 0.5)
    return sample


def nested(outer, inner):
    """A sampler that reads the finer box wherever a point is well inside it."""
    coarse, fine = sampler(outer), sampler(inner)
    low, high = inner.low + 2 * outer.cell, inner.high - 2 * outer.cell
    low[2] = -np.inf                                            # both boxes stand on the road

    def sample(points):
        total, free = coarse(points)
        held = np.all((points > low) & (points < high), axis=1)
        if held.any():
            total[held], free[held] = fine(points[held])
        return total, free
    return sample


def trace(box, seeds, step=None, longest=1.0, back=True, inner=None):
    """Streamlines through the seeds: a list of (points [n, 3] in m, speed / U [n]), each running downstream."""
    step = step or 0.4 * box.cell
    sample = nested(box, inner) if inner else sampler(box)
    ahead = _follow(sample, np.asarray(seeds, float), step, int(longest / step))
    if not back:
        return ahead
    behind = _follow(sample, np.asarray(seeds, float), -step, int(longest / step))
    return [(np.concatenate([b[0][:0:-1], a[0]]), np.concatenate([b[1][:0:-1], a[1]])) for a, b in zip(ahead, behind)]


def _follow(sample, points, step, count):
    def direction(p):
        velocity, free = sample(p)
        speed = np.linalg.norm(velocity, axis=1)
        return velocity / np.maximum(speed, 1e-9)[:, None], speed, free & (speed > SLOW)
    place, alive = points.copy(), np.arange(len(points))
    first, speed, free = direction(points)
    path, speeds, length = [points.copy()], [speed], np.ones(len(points), int)
    alive = alive[free]
    for _ in range(count):
        if not len(alive):
            break
        p = place[alive]
        k1, _, ok1 = direction(p)
        k2, _, ok2 = direction(p + step / 2 * k1)
        k3, _, ok3 = direction(p + step / 2 * k2)
        k4, _, ok4 = direction(p + step * k3)
        p = p + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        _, now, ok5 = direction(p)
        good = ok1 & ok2 & ok3 & ok4 & ok5
        alive = alive[good]
        place[alive] = p[good]
        speeds.append(np.zeros(len(points)))
        speeds[-1][alive] = now[good]
        path.append(place.copy())
        length[alive] += 1
    path, speeds = np.stack(path, axis=1), np.stack(speeds, axis=1)
    return [(path[i, :n], speeds[i, :n]) for i, n in enumerate(length)]


def rake(first, last, count):
    """Seeds along a straight line."""
    return np.linspace(first, last, count)


def curtain(corner, along, up, shape):
    """Seeds on a flat grid: corner + i along + j up."""
    i, j = np.meshgrid(np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij")
    return np.asarray(corner) + i.reshape(-1, 1) * np.asarray(along) + j.reshape(-1, 1) * np.asarray(up)


def apart(lines, distance, shortest=0.02):
    """Only as many of the lines, in the given order, as stay about `distance` from each other over most of their way.

    Lines that crowd together hide what they show. Space is cut into cubes of that size; a line is dropped when
    over half of its cubes touch a line already kept, and when it is shorter than `shortest`.
    """
    taken, kept = set(), []
    around = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    for points, speed in lines:
        if len(points) < 2 or np.linalg.norm(np.diff(points, axis=0), axis=1).sum() < shortest:
            continue
        cubes = np.unique(np.floor(points / distance).astype(int), axis=0)
        if np.mean([tuple(c) in taken for c in cubes.tolist()]) > 0.5:
            continue
        kept.append((points, speed))
        taken.update(map(tuple, (cubes[:, None] + around).reshape(-1, 3).tolist()))
    return kept


def unwound(lines, way=0.04, least=0.35):
    """Each line without the parts where it gets less than `least` of the way ahead that it runs, over `way` metres.

    Air that goes round and round in one place draws a ball. The longest part that goes somewhere is kept.
    """
    made = []
    for points, speed in lines:
        window = int(round(way / np.linalg.norm(points[1] - points[0]))) if len(points) > 1 else 0
        if not 0 < window < len(points):
            made.append((points, speed))
            continue
        curled = np.linalg.norm(points[window:] - points[:-window], axis=1) < least * way
        change = np.zeros(len(points) + 1, int)
        starts = np.flatnonzero(curled)
        np.add.at(change, starts, 1)
        np.add.at(change, starts + window + 1, -1)
        free = np.r_[0, np.cumsum(change[:-1]) == 0, 0].astype(int)
        first, last = np.flatnonzero(np.diff(free) == 1), np.flatnonzero(np.diff(free) == -1)
        if len(first):
            best = np.argmax(last - first)
            made.append((points[first[best]:last[best]], speed[first[best]:last[best]]))
    return made


def thinned(lines, spacing):
    """The lines with one point about every `spacing` metres, which is all that a smooth tube needs."""
    made = []
    for points, speed in lines:
        every = max(1, int(round(spacing / max(np.linalg.norm(points[1] - points[0]), 1e-12))))
        held = np.r_[0:len(points) - 1:every, len(points) - 1]
        made.append((points[held], speed[held]))
    return made


def streaks(heading, covered, length=34, grain=1.3, seed=1):
    """Oil on a surface as a picture sees it: noise smeared along `heading` [height, width, 2] (px right, px down).

    Line integral convolution (Cabral & Leedom 1993). Every pixel of `covered` is the mean of the noise met on the
    way `length` pixels ahead and behind. The way ends at the outline and where the next surface begins, which
    shows as a sudden turn. The result has mean 0 and standard deviation 1 on the covered pixels.
    """
    from scipy.ndimage import gaussian_filter
    noise = gaussian_filter(np.random.default_rng(seed).standard_normal(covered.shape), grain).astype(np.float32)
    size = np.linalg.norm(heading, axis=-1)
    unit = (heading / np.maximum(size, 1e-12)[..., None]).astype(np.float32)
    covered = covered & (size > 0)
    rows, columns = np.nonzero(covered)
    total, count = noise[rows, columns].copy(), np.ones(len(rows), np.float32)
    for sign in (-1, 1):
        y, x, last, alive = rows + 0.0, columns + 0.0, unit[rows, columns], np.arange(len(rows))
        for _ in range(length):
            y, x = y + sign * last[:, 1], x + sign * last[:, 0]
            i, j = np.rint(y).astype(int), np.rint(x).astype(int)
            good = (i >= 0) & (j >= 0) & (i < covered.shape[0]) & (j < covered.shape[1])
            good[good] = covered[i[good], j[good]]
            here = unit[i[good], j[good]]
            straight = np.einsum("ij,ij->i", here, last[good]) > 0.5
            good[good] = straight
            y, x, last, alive = y[good], x[good], here[straight], alive[good]
            total[alive] += noise[i[good], j[good]]
            count[alive] += 1
    made = np.zeros(covered.shape, np.float32)
    value = total / np.sqrt(count)
    made[rows, columns] = (value - value.mean()) / value.std()
    return made
