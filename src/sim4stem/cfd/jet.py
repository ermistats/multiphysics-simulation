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

with one length k. The runs on the test car follow this from C = 60 to 630 cm2, and so do published measurements on a
cylinder with a jet in its flat base of area S: k = c sqrt(S). C falls from infinity at the start through 500 cm2
half way through the thrust to zero.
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
BASE_CM2 = 26 * 26e-2                                   # the flat back of the test car round the cartridge
RANGE_CM = tuple(c * BASE_CM2 ** 0.5 for c in PUBLISHED.values())

# {(cells near the car in mm, width of the jet in mm): ((C, CdA added by the jet, its error), ...)}, all in cm2.
# C = 208 is averaged over 36 car lengths. Repeats of the short runs, 5 to 14 lengths, differ by up to 0.6, so those
# with 5 carry 0.5 and not the smaller error of their own time average.
ADDED = {(2, 12): ((63, 2.00, 0.25), (208, 3.45, 0.10), (632, 6.59, 0.50)),
         (2, 16): ((237, 7.39, 0.50),),
         (1, 12): ((191, 4.05, 0.50),),
         (1, 8): ((211, 5.03, 0.50),)}


def matched_width(flow, thrust, density=1.22):
    """Width (m) of a jet of air with this mass flow (kg/s) and momentum flux (N)."""
    return 2 * flow / math.sqrt(math.pi * density * thrust)


def pull(points):
    """(k in cm, its standard error) from rows of ADDED."""
    c, added, error = np.array(points, float).T
    weight = c / error ** 2
    return float((np.sqrt(c) * added / error ** 2).sum() / weight.sum()), float(weight.sum() ** -0.5)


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
