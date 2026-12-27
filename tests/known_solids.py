# © 2026 Ermis Tatsis. All rights reserved.
"""Solids made in code whose volumes are known in closed form, to check the geometry code against.

    loft    rectangles along x whose sides are linear between stations: planes, so each
            piece is a prismatoid,  V = L (A1 + 4 Am + A2) / 6
    ring    a profile (r, y) turned about the y axis in n flat facets. A regular n-gon of
            circumradius r has area f pi r^2 and polar moment g pi r^4 / 2 with
            f = sin(2 pi/n) / (2 pi/n),  g = f (2 + cos(2 pi/n)) / 3
    prism   a closed outline extruded along y

build() puts them together as a body on four wheels. It is a measuring piece for the tests and
nothing else: no result, picture or document uses it. Dimensions are millimetres; the meshes are
in metres, in the frame of car.py (x downstream from the front axle, y across, z up from the track).
"""

from dataclasses import dataclass

import numpy as np

from sim4stem.geometry.mesh import Mesh, merged


@dataclass(frozen=True)
class Shape:
    wheelbase: float = 130.0
    wheel_diameter: float = 28.4
    rim: float = 0.8                    # radial thickness of the running surface
    web: float = 0.8                    # thickness of the disc between hub and rim
    front_wheel: tuple = (20.5, 13.0)   # inner face from the centre plane, width
    rear_wheel: tuple = (18.0, 15.5)
    chamber_diameter: float = 18.2
    chamber_height: float = 35.0
    chamber_from: float = 107.0         # closed end, behind the front axle
    chamber_depth: float = 50.0
    pod_half_width: float = 28.5
    deck: float = 47.0                  # top of the body in front of the chamber
    pod_ahead: float = 32.0             # widest place of the pods, ahead of the rear axle
    bonnet: float = 28.0                # top of the body behind the front wheels
    waist: float = 12.0                 # half width of the body there
    tail: float = 13.0                  # half width of the rear face, and how far it reaches below the chamber's axis
    wing_angle: float = 0.0             # front wing, trailing edge up, degrees
    dish: float = 0.0                   # wheel discs: 0 in the middle, 1 flush with the outer face
    facets: int = 96                    # round a wheel and the chamber; a multiple of 4


@dataclass(frozen=True)
class TestCar:
    mesh: Mesh                  # one mesh; the names of its objects are the keys below
    volume: dict                # m3, exact for the facets drawn
    wheel_second: dict          # m5, int r^2 dV of each wheel about its axle, exact for the facets

    __test__ = False            # not a pytest class


def loft(stations):
    """(mesh, volume) of rectangles (x, half width, bottom, top)."""
    vertices = [(x, side * half, z) for x, half, low, high in stations for side, z in ((-1, low), (1, low), (1, high), (-1, high))]
    faces = [(0, 3, 2), (0, 2, 1)]
    for s in range(len(stations) - 1):
        a = 4 * s
        for k in range(4):
            p, q = a + k, a + (k + 1) % 4
            faces += [(p, q, q + 4), (p, q + 4, p + 4)]
    e = 4 * (len(stations) - 1)
    faces += [(e, e + 1, e + 2), (e, e + 2, e + 3)]
    volume = 0.0
    for (x1, w1, l1, h1), (x2, w2, l2, h2) in zip(stations, stations[1:]):
        middle = (w1 + w2) * (h1 - l1 + h2 - l2) / 2
        volume += (x2 - x1) / 6 * (2 * w1 * (h1 - l1) + 4 * middle + 2 * w2 * (h2 - l2))
    return Mesh(np.array(vertices, float), np.array(faces)), volume


def bore(body, volume, closed_x, radius, height, facets):
    """Open a round chamber in the rear face of a loft, forward to closed_x."""
    count = len(body.vertices)
    angle = np.arange(facets) * 2 * np.pi / facets
    circle = np.column_stack([radius * np.cos(angle), height + radius * np.sin(angle)])
    rear = body.vertices[-1, 0]
    rings = np.concatenate([np.column_stack([np.full(facets, x), circle]) for x in (rear, closed_x)])
    vertices = np.concatenate([body.vertices, rings, [(closed_x, 0.0, height)]])
    corner = {0: count - 2, 1: count - 1, 2: count - 4, 3: count - 3}      # one per quadrant of the circle
    faces = list(body.faces[:-2])
    for i in range(facets):
        a, b, quadrant = count + i, count + (i + 1) % facets, 4 * i // facets
        faces += [(corner[quadrant], b, a), (a, b, b + facets), (a, b + facets, a + facets), (count + 2 * facets, a + facets, b + facets)]
        if (i + 1) % (facets // 4) == 0:
            faces.append((corner[quadrant], corner[(quadrant + 1) % 4], b))
    hole = facets / 2 * np.sin(2 * np.pi / facets) * radius ** 2 * (rear - closed_x)
    return Mesh(vertices, np.array(faces)), volume - hole


def ring(profile, facets, centre=(0.0, 0.0)):
    """(mesh, volume, int r^2 dV) of a closed profile (r, y) turned about the y axis through centre (x, z)."""
    r, y = np.asarray(profile, float).T
    if np.sum(r * np.roll(y, -1) - np.roll(r, -1) * y) > 0:
        r, y = r[::-1], y[::-1]
    n, angle = len(r), np.arange(facets) * 2 * np.pi / facets
    vertices = np.stack([centre[0] + np.outer(np.cos(angle), r), np.tile(y, (facets, 1)), centre[1] + np.outer(np.sin(angle), r)], axis=2)
    i, k = (g.ravel() for g in np.meshgrid(np.arange(facets), np.arange(n), indexing="ij"))
    a, b, c, d = i * n + k, i * n + (k + 1) % n, (i + 1) % facets * n + (k + 1) % n, (i + 1) % facets * n + k
    faces = np.concatenate([np.column_stack([a, c, b]), np.column_stack([a, d, c])])
    s, dy = np.roll(r, -1), y - np.roll(y, -1)
    turn = 2 * np.pi / facets
    f = np.sin(turn) / turn
    volume = f * np.pi * np.sum(dy * (r * r + r * s + s * s)) / 3
    second = f * (2 + np.cos(turn)) / 3 * np.pi / 2 * np.sum(dy * sum(r ** (4 - m) * s ** m for m in range(5))) / 5
    return Mesh(vertices.reshape(-1, 3), faces), volume, second


def prism(upper, lower, y0, y1):
    """(mesh, volume) between two lines of points (x, z) with common ends, extruded from y0 to y1."""
    n = len(upper)
    outline = np.concatenate([upper, lower[-2:0:-1]])
    m = len(outline)
    vertices = np.concatenate([np.column_stack([outline[:, 0], np.full(m, y), outline[:, 1]]) for y in (y0, y1)])
    under = np.concatenate([[0], np.arange(m - 1, n - 1, -1), [n - 1]])     # lower line, front to rear
    faces = []
    for i in range(n - 1):
        a, b, c, d = i, i + 1, under[i + 1], under[i]
        faces += [t for t in ((a, c, b), (a, d, c)) if len(set(t)) == 3]
    faces += [(a + m, c + m, b + m) for a, b, c in faces]
    for i in range(m):
        j = (i + 1) % m
        faces += [(i, j + m, i + m), (i, j, j + m)]
    x, z = outline.T
    enclosed = abs(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)) / 2
    return Mesh(vertices, np.array(faces)), enclosed * abs(y1 - y0)


def aerofoil(front, chord, height, thickness, points=33, angle=0.0):
    """Symmetric wing section, half thickness proportional to sqrt(s) (1 - s), closed at both ends.

    `angle` lifts the trailing edge by so many degrees about the leading edge, which stays where it is.
    """
    s = (1 - np.cos(np.linspace(0, np.pi, points))) / 2
    half = np.sqrt(s) * (1 - s)
    half *= thickness / 2 / half.max()
    half[[0, -1]] = 0.0
    x = front + chord * s
    lines = np.column_stack([x, height + half]), np.column_stack([x, height - half])
    if angle:
        c, d = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        lines = tuple((line - (front, height)) @ np.array([[c, d], [-d, c]]) + (front, height) for line in lines)
    return lines


def build(shape=Shape()):
    parts, volume, second = {}, {}, {}

    def add(name, mesh, enclosed):
        parts[name] = Mesh(mesh.vertices * 1e-3, mesh.faces, names=(name,))
        volume[name] = enclosed * 1e-9

    def box(name, x0, x1, y0, y1, z0, z1):
        mesh, enclosed = loft([(x0, (y1 - y0) / 2, z0, z1), (x1, (y1 - y0) / 2, z0, z1)])
        add(name, mesh.placed(offset=(0, (y0 + y1) / 2, 0)), enclosed)

    base, r = shape.wheelbase, shape.wheel_diameter / 2
    rear = shape.chamber_from + shape.chamber_depth
    body, enclosed = loft([(-16, 9, 5, 22), (28, shape.waist, 4, shape.bonnet), (40, shape.waist + 2, 3.5, shape.bonnet + 6),
                           (base - shape.pod_ahead, shape.pod_half_width, 3.5, shape.deck), (base - 19, 14, 14, 48),
                           (rear, shape.tail, shape.chamber_height - shape.tail, shape.chamber_height + 13)])
    add("body", *bore(body, enclosed, shape.chamber_from, shape.chamber_diameter / 2, shape.chamber_height, shape.facets))
    add("nose", *loft([(-52, 6, 6, 13), (-18, 6, 5, 20), (-16, 9, 5, 22)]))
    seat = 10.8 + (shape.waist - 12) * 16 / 44          # the front axle starts 0.7 mm beside the body, which is this much wider there
    for side, sign in (("left", -1), ("right", 1)):
        add(f"front wing {side}", *prism(*aerofoil(-41, 18, 10, 2.4, angle=shape.wing_angle), *sorted((sign * 6, sign * 32))))
        box(f"front end plate {side}", -42, -21, *sorted((sign * 32, sign * 33.2)), 4, 19)
        box(f"rear end plate {side}", 149.5, 166, *sorted((sign * 28, sign * 29.2)), 50, 64)
        box(f"pylon {side}", 151, 155.5, *sorted((sign * 6, sign * 7.5)), 48, 56.8)
        for axle, x, (inner, width) in (("front", 0.0, shape.front_wheel), ("rear", base, shape.rear_wheel)):
            middle = inner + width / 2
            hub, disc = (sign * shape.dish * (width / 2 - half) for half in (3, shape.web / 2))
            profile = [(1.55, hub - 3), (3.5, hub - 3), (3.5, disc - shape.web / 2), (r - shape.rim, disc - shape.web / 2), (r - shape.rim, -width / 2), (r, -width / 2),
                       (r, width / 2), (r - shape.rim, width / 2), (r - shape.rim, disc + shape.web / 2), (3.5, disc + shape.web / 2), (3.5, hub + 3), (1.55, hub + 3)]
            mesh, enclosed, turned = ring([(p, sign * middle + q) for p, q in profile], shape.facets, (x, r))
            add(f"wheel {axle} {side}", mesh, enclosed)
            second[f"wheel {axle} {side}"] = turned * 1e-15
        stub, enclosed = _pin(*sorted((sign * seat, sign * _axle_end(shape.front_wheel, shape.dish))), (0.0, r))
        add(f"axle front {side}", stub, enclosed)
    add("rear wing", *prism(*aerofoil(149.5, 16, 58, 2.4), -28, 28))
    half = _axle_end(shape.rear_wheel, shape.dish)
    add("axle rear", *_pin(-half, half, (base, r)))
    return TestCar(merged(parts.values()), volume, second)


def _axle_end(wheel, dish):
    """Outer end of the hub."""
    inner, width = wheel
    return inner + width / 2 + 3 + dish * (width / 2 - 3)


def _pin(y0, y1, centre, radius=1.5, facets=32):
    """A plain round bar along y."""
    angle = np.arange(facets) * 2 * np.pi / facets
    circle = np.column_stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)])
    vertices = np.concatenate([np.column_stack([circle[:, 0], np.full(facets, y), circle[:, 1]]) for y in (y0, y1)])
    faces = [(0, i, i + 1) for i in range(1, facets - 1)] + [(facets, facets + i + 1, facets + i) for i in range(1, facets - 1)]
    for i in range(facets):
        j = (i + 1) % facets
        faces += [(i, i + facets, j + facets), (i, j + facets, j)]
    return Mesh(vertices, np.array(faces)), facets / 2 * np.sin(2 * np.pi / facets) * radius ** 2 * (y1 - y0)
