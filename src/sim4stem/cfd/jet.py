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
k = c sqrt(S) while the jet is slower than sound. A choked jet follows it only roughly, and nobody has measured one near
the cartridge's 50 bar. A tail that narrows to the nozzle hardly feels the jet, so S is the flat base alone.

No jet has been flown on the real car. What it costs is a RANGE, about 1 to 10 ms, and K_CM only a value inside it.

    python -m sim4stem.cfd.jet
"""

from dataclasses import dataclass
import math

import numpy as np

from ..dynamics import trajectory

# c = k / sqrt(S) of a 102 mm cylinder with a 19 mm air jet, S its base: A. H. Craven, College of Aeronautics, figure 7 of
# Note 60 (1957) and figure 5a of Report 129 (1960), both read twice. A choked jet, which leaves with more than the air's
# pressure, starts to mix further back and pulls less than a slower one with the same push. How much less, his two reports
# do not agree on: 22 to 34 % in the first and three times in the second, where c also grows from 0.043 at T / (q S) = 13
# to 0.070 at 65. His jets had up to about 5 (Note 60) and 6.7 times (Report 129) the air's pressure, the cartridge has 50.
PUBLISHED = {"choked, Report 129": 0.06, "choked, Note 60": 0.125, "slower than sound": 0.165}
AT_MOST_PRESSED = 0.025, 0.097                          # c at 5 to 6.7 times the air's pressure, the nearest that he came to 50
FROM_BEHIND = 0.38                                      # estimated share of the pull that is left when the jet starts 14.5 mm
#                                                         behind the base, not in it (the jet as a line of sinks)
BASE_CM2 = 5.11                                         # tail() of the real car: its flat back, the cartridge's hole included
K_CM = PUBLISHED["choked, Report 129"] * BASE_CM2 ** 0.5        # inside the range and uncertain by a factor of two each way
RANGE_CM = tuple(c * BASE_CM2 ** 0.5 for c in (FROM_BEHIND * AT_MOST_PRESSED[0], AT_MOST_PRESSED[1]))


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


def main():
    from ..models import car, paper
    cartridge = paper.cartridge()
    rows = {**{f"c = {c:.3f}, {name}": c for name, c in PUBLISHED.items()}, "least, c at the highest pressures and from behind": RANGE_CM[0] / BASE_CM2 ** 0.5,
            "most, c at the highest pressures": RANGE_CM[1] / BASE_CM2 ** 0.5}
    for name, c in rows.items():
        print(f"{name:52s}{1e3 * cost(car.CAR, cartridge, c * BASE_CM2 ** 0.5):6.1f} ms")
    print("None of this was measured near the cartridge's 50 bar.")


if __name__ == "__main__":
    main()
