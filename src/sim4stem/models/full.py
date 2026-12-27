# © 2026 Ermis Tatsis. All rights reserved.
"""Everything at once: the boiling cartridge drives a whole car that slips, lifts, rolls, rubs and weaves.

    layer 1     the paper's model
    layer 2     a cartridge that boils and cools, pushed by the car's own acceleration (cartridge/transient.py)
    layer 3     a rigid body on four wheels that slip and lift, held straight (mechanics/body.py)
    layer 4     ball bearings and wheel windage from a published rig (mechanics/resistance.py)
    layer 5     the same body free to sway, yaw and roll against the tether line
    layer 6     side force, yaw moment and extra drag of the air while the car points off its path (cfd/yaw.py).
                They were computed on the generated test car and are borrowed for every other car

Layers 3 to 6 are one system of 17 equations, solved together. Nothing is fitted to a race time. The
cartridge's hole, cone, opening and boiling come from one published stand curve; grip, guide friction,
balance and misalignment are assumed. So this is a prediction to test, not a better answer than the
paper's model.
"""

from dataclasses import dataclass

from ..cartridge.closures import STAND_FIT
from ..cartridge.transient import TransientCartridge
from ..cfd.yaw import in_yaw
from ..mechanics import body
from ..mechanics.lateral import Alignment
from ..mechanics.resistance import TestedWheel
from ..mechanics.tether import Line
from ..mechanics.vehicle import Chassis
from . import paper


@dataclass
class Full:
    layers: list            # [(name, finish time s)], each with everything above it
    run: body.BodyRun       # the race with every layer
    cartridge: object

    @property
    def finish_time(self):
        return self.layers[-1][1]


def simulate(car=paper.CAR_A, chassis=Chassis(), shape=body.Shape(), grip=(0.36, 0.30), wheels=TestedWheel(), line=Line(),
             alignment=Alignment(0.25, -0.10, 0.2, 0.1, 0.3), cartridge=None, air_density=1.22, **settings):
    """Race the car with every layer. `cartridge` holds TransientCartridge settings; the default is the stand's."""
    gas = TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg, **(STAND_FIT if cartridge is None else cartridge))
    layers = [("The paper's model", paper.race(car, paper.cartridge(), air_density=air_density).finish_time),
              ("Cartridge that boils and cools", paper.race(car, gas, air_density=air_density).finish_time)]
    whole = dict(chassis=chassis, shape=shape, grip=grip, line=line, air_density=air_density, **settings)
    layers.append(("Wheels that slip and lift", body.race(car, gas, straight=True, **whole).finish_time))
    whole |= dict(front=wheels, rear=wheels)
    layers.append(("Bearings and wheel windage", body.race(car, gas, straight=True, **whole).finish_time))
    layers.append(("Weave against the tether line", body.race(car, gas, alignment=alignment, **whole).finish_time))
    run = body.race(car, gas, alignment=alignment, **whole | dict(shape=in_yaw(shape)))
    layers.append(("The air on the weaving car", run.finish_time))
    return Full(layers, run, gas)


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
