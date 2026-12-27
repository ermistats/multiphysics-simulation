# © 2026 Ermis Tatsis. All rights reserved.
"""Everything at once: the boiling cartridge drives a whole car that slips, lifts, rolls, rubs and weaves.

    layer 1     the paper's model
    layer 2     a cartridge that boils and cools, pushed by the car's own acceleration (cartridge/transient.py)
    layer 3     a rigid body on four wheels that slip and lift, held straight (mechanics/body.py)
    layer 4     ball bearings and wheel windage from a published rig (mechanics/resistance.py)
    layer 5     the same body free to sway, yaw and roll against the tether line
    layer 6     on request: side force, yaw moment and extra drag of the air while the car points off its path
                (cfd/yaw.py). Flown with our car, but in 1 mm cells, so it is left out unless asked for. Another car
                needs numbers of its own

Layers 3 to 5 are one system of 17 equations, solved together. Nothing is fitted to a race time. The
cartridge's hole, cone, opening and boiling come from one published stand curve; grip, guide friction,
balance and misalignment are assumed. So this is a prediction to test, not a better answer than the
paper's model.
"""

from dataclasses import dataclass

from ..cartridge.closures import STAND_FIT
from ..cartridge.transient import TransientCartridge
from ..cfd.yaw import DRAG_HEIGHT_MM, in_yaw
from ..mechanics import body
from ..mechanics.lateral import Alignment
from ..mechanics.resistance import TestedWheel
from . import car as real, paper


@dataclass
class Full:
    layers: list            # [(name, finish time s)], each with everything above it
    run: body.BodyRun       # the race with every layer
    cartridge: object

    @property
    def finish_time(self):
        return self.layers[-1][1]


def crosswise_air(car, chassis, shape):
    """{chassis, shape} for layer 6: with the numbers that the Shape brings, or with our car's if it is our car.

    Our drag then acts where the tunnel has it, because the heights of side force and drag were read together.
    """
    if shape != shape.without_air:
        return dict(chassis=chassis, shape=shape)
    if (car.name, shape) != (real.CAR.name, real.SHAPE):
        raise ValueError(f"The air of a car off its path is known for our car only, not for {car.name}. Give the Shape its own numbers, "
                         "or borrow ours openly with cfd.yaw.in_yaw(shape).")
    return dict(chassis=chassis.with_(drag_height_mm=DRAG_HEIGHT_MM), shape=in_yaw(shape))


def simulate(car=real.CAR, chassis=real.CHASSIS, shape=real.SHAPE, grip=(0.36, 0.30), wheels=TestedWheel(), line=real.LINE,
             alignment=Alignment(0.25, -0.10, 0.2, 0.1, 0.3), cartridge=None, air_density=1.22, crosswise=False, **settings):
    """Race the car with every layer. `cartridge` holds TransientCartridge settings; the default is the stand's.

    `crosswise` adds layer 6, for our car or for one whose Shape has the numbers (crosswise_air).
    """
    if crosswise:                                       # layers 3 to 5 have the drag at the same height, but none of that air
        slanted = crosswise_air(car, chassis, shape)
        chassis, shape = slanted["chassis"], shape.without_air
    gas = TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg, **(STAND_FIT if cartridge is None else cartridge))
    layers = [("The paper's model", paper.race(car, paper.cartridge(), air_density=air_density).finish_time),
              ("Cartridge that boils and cools", paper.race(car, gas, air_density=air_density).finish_time)]
    whole = dict(chassis=chassis, shape=shape, grip=grip, line=line, air_density=air_density, **settings)
    layers.append(("Wheels that slip and lift", body.race(car, gas, straight=True, **whole).finish_time))
    whole |= dict(front=wheels, rear=wheels)
    layers.append(("Bearings and wheel windage", body.race(car, gas, straight=True, **whole).finish_time))
    run = body.race(car, gas, alignment=alignment, **whole)
    layers.append(("Weave against the tether line", run.finish_time))
    if crosswise:
        run = body.race(car, gas, alignment=alignment, **whole | slanted)
        layers.append(("The air on the weaving car", run.finish_time))
    return Full(layers, run, gas)


def main(argv=None):
    import argparse
    argparse.ArgumentParser(prog="sim4stem full", description="The car with every layer of physics, one after the other.").parse_args(argv)
    before = None
    for name, time in simulate().layers:
        print(f"{name:34s}{time:8.4f} s" + ("" if before is None else f"{1e3 * (time - before):+8.1f} ms"))
        before = time
    print("Nothing here is fitted to a race time. Grip, guide friction, balance and misalignment are assumed.")


if __name__ == "__main__":
    main()
