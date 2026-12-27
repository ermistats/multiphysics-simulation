# © 2026 Ermis Tatsis. All rights reserved.
"""The car that every command, chart and result starts from: a real one, from its CAD file.

What the shape gives was computed from the file (geometry/own.py) and is exact for the drawing:
wheels, wheelbase, thrust line, tracks, line guides. The rest is not in a drawing, and each value says where it is from:

    mass        51.0 g without its cartridge. WEIGHED by its owner, 27 December 2026. The rules ask for 48.0 at least
    wheels      1.5 g each. WEIGHED by its owner, one number for all four, taken as a whole wheel with its disc
    densities   body block 0.16 g/cm3, everything else as one density that makes up the 51.0 g (0.74). ASSUMED; they set
                the balance. Each wheel gets the density that makes it 1.5 g, and with the shape in the file that gives
                its inertia, 1.66 g cm2, well under the 2.6 to 2.9 of the paper's seven cars
    drag        COMPUTED, 16.54 cm2: the fine wind tunnel in quiet air, 0.25 mm cells on the wings, the guides and
                the sharp edges, 0.5 mm elsewhere. How far to trust it: docs/ideas/cfd-sparse.md
    friction    2.25 %, BORROWED from a tilt test of another car of the class

So a time computed with it is a forecast with stated assumptions. Put each axle on the scales for the balance, tilt
the car until it rolls for the friction, and put the numbers in here.
"""

from ..dynamics.trajectory import Car
from ..mechanics.body import Shape
from ..mechanics.tether import Line
from ..mechanics.vehicle import Chassis

DRAG_AREA_CM2 = 16.54

CAR = Car(mass_g=51.0, drag_ref_n=round(0.5 * 1.22 * 20.0 ** 2 * DRAG_AREA_CM2 * 1e-4, 4), incline_percent=2.25,
          wheel_diameter_mm=28.50, wheel_inertia_g_cm2=1.657, name="the car")
CHASSIS = Chassis(wheelbase_mm=138.0, body_com_behind_mm=81.6, body_com_height_mm=21.1, cartridge_behind_mm=171.0,
                  thrust_height_mm=34.0, body_gyration_mm=69.5, guide_height_mm=7.5, rear_guide_behind_mm=138.5)
SHAPE = Shape(front_track_mm=52.6, rear_track_mm=57.0, roll_gyration_mm=22.5, yaw_gyration_mm=71.6)
LINE = Line(guide_spacing_m=0.145)
WHEEL_G = 1.5
DENSITY = {"body-1": 0.16, "*": 0.742}       # g/cm3, all but the wheels


def weigh(geometry):
    """Give every body of the car's CarGeometry the density that belongs to the weights above."""
    for body in geometry.bodies:
        body.density = 1e3 * DENSITY.get(body.name, DENSITY["*"])
    for wheel in geometry.wheels:
        volume = sum(body.mesh.signed_volume for body in wheel.bodies)
        for body in wheel.bodies:
            body.density = 1e-3 * WHEEL_G / volume
    return geometry
