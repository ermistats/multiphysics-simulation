# © 2026 Ermis Tatsis. All rights reserved.
"""What the cartridge's jet does to the drag of the car it drives.

    m a = T - D_off - D_jet - rolling
    T       the cartridge model: momentum flux and pressure of the hole against still air at p_a. The hole is
            choked, so T does not know what the air behind the car does
    D_off   pressure and friction on every outer wall with the jet off, p_a counted as zero
    D_jet   the same walls with the jet on, less D_off. The nozzle's cells are not in it: the push on them is T
            once more. The simulated nozzle is wider than the hole, so the round end that it sits in is counted
            as wall in both runs, at the pressure of the body's rear face

The solver cannot run a sonic jet of CO2 and dry ice, but away from the hole a jet in air is known by its momentum
flux J = T alone: it draws in 0.28 sqrt(rho J) kg/s per metre of its length, whatever it is made of. So the hole is
replaced by a wider, slower jet of air with the same J, and the width is varied. Air of the width

    d = 2 m' / sqrt(pi rho J)                       m' the mass flow of the gas

carries the same mass as well: 11 mm at the start of the race, 8 mm half way and 4 mm at the end.

The jet draws air along the car and out of the wake behind it. That air is fast in proportion to sqrt(T / rho), and
while it is slow against the car the drag it adds is the product of both speeds,

    D_jet = k sqrt(q T)      or      CdA(on) - CdA(off) = k sqrt(C),    C = T / q,  q = rho v^2 / 2

with one length k. Published measurements on a cylinder with a jet in its flat base of area S follow it with
k = c sqrt(S). A tail that narrows to the nozzle hardly feels the jet, so S is the flat base alone.

No jet has been flown on the real car. Its number is the published c on the base in its CAD file.
"""

from dataclasses import dataclass
import math

import numpy as np

from ..dynamics import trajectory

# c = k / sqrt(S), read off figure 7 of A. H. Craven's Note 60 (1957) and figure 5a of his Report 129 (1960), College of
# Aeronautics: a 102 mm cylinder with a 19 mm air jet, S its base, T / (q S) from 10 to 60. A jet that is choked and
# leaves with more than the air's pressure starts to mix further back and pulls three times less than the same push
# at a lower speed. The cartridge's jet is choked, at 50 bar where his had up to 4.6.
PUBLISHED = {"choked": 0.06, "subsonic": 0.165}
BASE_CM2 = 5.11                                         # tail() of the real car: its flat back, the cartridge's hole included
K_CM = PUBLISHED["choked"] * BASE_CM2 ** 0.5            # the best single number, because the cartridge's hole is choked


@dataclass(frozen=True)
class Tail:
    """The back of a car round its cartridge."""

    flat_cm2: float             # the rear face, cartridge included
    taper_cm2: float            # what the body narrows by on the way there, seen from behind
    standoff_mm: float          # from the rear face to the end of the cartridge, where the jet begins


def tail(geometry, reach=0.022):
    """The Tail of a CarGeometry: faces of the body that look back, within `reach` metres of the cartridge's axis."""
    chamber, flat, taper = geometry.chamber, 0.0, 0.0
    for body in (b for b in geometry.bodies if b.role == "body"):
        middle, area = body.mesh.triangles.mean(axis=1), body.mesh.area_vectors
        away = np.hypot(*(middle - chamber.opening)[:, 1:].T)
        size = np.linalg.norm(area, axis=1)
        looks_back = (area[:, 0] > 0) & (away > chamber.diameter / 2) & (away < reach) & (middle[:, 0] > chamber.closed[0])
        rear = looks_back & (area[:, 0] > 0.95 * size) & (middle[:, 0] > chamber.opening[0] - 5e-4)
        flat, taper = flat + area[rear, 0].sum(), taper + area[looks_back & ~rear, 0].sum()
    hole = math.pi * chamber.diameter ** 2 / 4
    return Tail(1e4 * float(flat + hole), 1e4 * float(taper), 1e3 * float(chamber.cartridge_end[0] - chamber.opening[0]))


def matched_width(flow, thrust, density=1.22):
    """Width (m) of a jet of air with this mass flow (kg/s) and momentum flux (N)."""
    return 2 * flow / math.sqrt(math.pi * density * thrust)


@dataclass
class Pulled:
    """A cartridge with the jet's drag taken off its thrust, at the speeds that `run` (trajectory.Run) had.

    The jet changes the speed by a fraction of a per cent, so once is enough.
    """

    cartridge: object
    run: trajectory.Run
    k_cm: float
    air_density: float = 1.22

    def __post_init__(self):
        self.gas_kg, self.knee_kg = self.cartridge.gas_kg, self.cartridge.knee_kg

    def __call__(self, gas):
        flow, thrust, *rest = self.cartridge(gas)
        speed = float(np.interp(-gas, -self.run.gas, self.run.v))
        return (flow, thrust - 1e-2 * self.k_cm * speed * math.sqrt(0.5 * self.air_density * max(thrust, 0.0)), *rest)


def cost(car, cartridge, k_cm, air_density=1.22, **settings):
    """Seconds that the jet's drag adds to the race of the paper's equations."""
    plain = trajectory.race(car, cartridge, air_density=air_density, **settings)
    taken = Pulled(cartridge, plain, k_cm, air_density)
    return trajectory.race(car, taken, air_density=air_density, **settings).finish_time - plain.finish_time
