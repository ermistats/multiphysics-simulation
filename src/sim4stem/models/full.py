# © 2026 Ermis Tatsis. All rights reserved.
"""Everything at once: the boiling cartridge drives a planar car that slips, lifts, rubs and weaves.

    layer 1     the paper's model
    layer 2     a cartridge that boils and cools, pushed by the car's own acceleration (cartridge/transient.py)
    layer 3     axle loads, wheel slip and rear-axle lift (mechanics/vehicle.py)
    layer 4     ball bearings and wheel windage from a published rig (mechanics/resistance.py)
    layer 5     the weave against the tether line (mechanics/lateral.py), whose drag is fed back into the race

Nothing is fitted to a race time. The cartridge's hole, cone, opening and boiling come from one published
stand curve; grip, guide friction, balance and misalignments are assumed. So this is a prediction to test,
not a better answer than the paper's model.
"""

from dataclasses import dataclass

from ..cartridge.closures import STAND_FIT
from ..cartridge.transient import TransientCartridge
from ..mechanics.lateral import Alignment, weave
from ..mechanics.resistance import TestedWheel
from ..mechanics.tether import Line
from ..mechanics.vehicle import Chassis, race
from . import paper


@dataclass
class Full:
    layers: list            # [(name, finish time s)], each with everything above it
    run: object             # the last PlanarRun
    side: object            # its SideRun
    cartridge: object

    @property
    def finish_time(self):
        return self.layers[-1][1]


def arms(car, chassis):
    """Centre of mass to the front axle, the rear axle and the rear guide (m), cartridge full."""
    behind = chassis.balance(car.mass_g * 1e-3, car.cartridge_filled_g * 1e-3, 0.5e-3 * car.wheel_diameter_mm)[0]
    return behind, 1e-3 * chassis.wheelbase_mm - behind, 1e-3 * chassis.rear_guide_behind_mm - behind


def simulate(car=paper.CAR_A, chassis=Chassis(), grip=(0.36, 0.30), wheels=TestedWheel(), line=Line(),
             alignment=Alignment(0.25, -0.10, 0.2, 0.1, 0.3), cartridge=None, air_density=1.22, settled=2e-4, **precision):
    """Race the car with every layer. `cartridge` holds TransientCartridge settings; the default is the stand's.

    The weave slows the car, and a slower car weaves differently, so the two are repeated until the finish
    time changes by less than `settled` seconds twice in a row (once can be chance: car B's second pass).
    """
    precision = {"step": 2e-3, "rtol": 1e-8, "atol": 1e-10, **precision}
    gas = TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg, **(STAND_FIT if cartridge is None else cartridge))
    layers = [("The paper's model", paper.race(car, paper.cartridge(), air_density=air_density).finish_time)]
    layers.append(("Cartridge that boils and cools", race(car, gas, air_density=air_density, **precision).finish_time))
    body = dict(chassis=chassis, grip=grip, line=line, air_density=air_density, **precision)
    layers.append(("Wheels that slip and lift", race(car, gas, **body).finish_time))
    body |= dict(front=wheels, rear=wheels)
    run = race(car, gas, **body)
    layers.append(("Bearings and wheel windage", run.finish_time))
    quiet = 0
    for _ in range(15):
        before = run.finish_time
        side = weave(run, alignment, line, grip[1], *arms(car, chassis))
        run = race(car, gas, **body, side_drag=side.side_drag())
        quiet = quiet + 1 if abs(run.finish_time - before) < settled else 0
        if quiet == 2:
            break
    else:
        raise ValueError("The race and the weave do not settle on one finish time.")
    layers.append(("Weave against the tether line", run.finish_time))
    return Full(layers, run, side, gas)


def main(argv=None):
    import argparse
    from ..mechanics.study import MEASURED_S
    argparse.ArgumentParser(prog="sim4stem full", description="Cars A and B with every layer of physics, one after the other.").parse_args(argv)
    for car in (paper.CAR_A, paper.CAR_B):
        before = None
        print(f"Car {car.name}, measured {MEASURED_S[car.name]:.4f} s")
        for name, time in simulate(car).layers:
            print(f"  {name:34s}{time:8.4f} s" + ("" if before is None else f"{1e3 * (time - before):+8.1f} ms"))
            before = time
    print("Nothing here is fitted to a race time. Grip, guide friction, balance and misalignment are assumed.")


if __name__ == "__main__":
    main()
