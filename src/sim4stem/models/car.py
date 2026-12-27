# © 2026 Ermis Tatsis. All rights reserved.
"""The car that every command, chart and result starts from: a real one, from its CAD file.

What the shape gives was computed from the file (geometry/own.py) and is exact for the drawing:
wheels, wheelbase, thrust line, tracks, line guides. The rest is not in a drawing, and each value says where it is from:

    mass        48.0 g, the least that the rules allow. ASSUMED until the car is on scales
    densities   body block 0.16, wheels 1.0 g/cm3 (printed nylon), everything else as one density that makes up
                the 48.0 g (0.53). ASSUMED; they set the balance and the wheels' inertia, 2.75 g cm2, which is
                inside the 2.6 to 2.9 of the paper's seven cars
    drag        COMPUTED, 16.65 cm2: the fine wind tunnel with 0.5 mm cells in quiet air. EARLY: the same solver reads a
                car-like body with a known drag 26 % too high at that cell size, so this is likelier too high than too low
    friction    2.25 %, BORROWED from a tilt test of another car of the class

So a time computed with it is a forecast with stated assumptions. Weigh the car and one wheel of each kind,
tilt it until it rolls, and put the numbers in here.
"""

from ..dynamics.trajectory import Car
from ..mechanics.body import Shape
from ..mechanics.tether import Line
from ..mechanics.vehicle import Chassis

DRAG_AREA_CM2 = 16.65

CAR = Car(mass_g=48.0, drag_ref_n=round(0.5 * 1.22 * 20.0 ** 2 * DRAG_AREA_CM2 * 1e-4, 3), incline_percent=2.25,
          wheel_diameter_mm=28.50, wheel_inertia_g_cm2=2.753, name="the car")
CHASSIS = Chassis(wheelbase_mm=138.0, body_com_behind_mm=80.4, body_com_height_mm=20.6, cartridge_behind_mm=171.0,
                  thrust_height_mm=34.0, body_gyration_mm=67.3, guide_height_mm=7.5, rear_guide_behind_mm=138.5)
SHAPE = Shape(front_track_mm=52.6, rear_track_mm=57.0, roll_gyration_mm=23.7, yaw_gyration_mm=69.9)
LINE = Line(guide_spacing_m=0.145)
DENSITY = {"body-1": 0.16, "wheel": 1.0, "*": 0.527}       # g/cm3
